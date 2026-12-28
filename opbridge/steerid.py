#!/usr/bin/env python3
"""Online steering identification: this car's "stick → body curvature" delay and gain (differs per car; needed by route
following outside of lane keeping).

Why: the delay compensation and full-lock curvature in route following (opbridge/turnassist.py RouteFollower) were constants
measured on a sedan (delay 0.7 s, full lock 0.14 1/m). On 2026-11-21 we drove a semi truck: the steering wheel turns slowly,
the yaw response lagged by about 1.2 s, and full-lock curvature was only half → route following swung lock to lock every
~6 s (stick beyond ±0.9 63% of the time).
openpilot's own lagd learns delay the same way, but only while openpilot is steering; route following is the bridge's own
controller.

Method (cross-correlation, like lagd):
- every control tick log (time, commanded nominal curvature, measured body curvature = −yaw rate / speed), only at 1–12 m/s;
- every 2 s resample the last 24 s (0.05 s), compute the correlation at each delay in 0.2–2.0 s and take the maximum;
- accept only if the command moves enough (std ≥ 0.02 1/m), peak correlation ≥ 0.55 and paired samples ≥ 8 s;
- gain = regression slope of actual on nominal curvature at that delay; delay and gain are each smoothed exponentially and
  clamped to sane ranges.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SteerIdConfig:
    # Give the result to route following. Off since 2026-12-20: the yaw rate it learns from is the chase camera's, which lags behind
    # the car and turns less. D80: 1.17 s and 0.99 learned, 0.6 s and 1.5 true -> the stick swung five times on the way to the
    # corner. Over 8 drives the prediction was off by 8.4 deg with the learned values, 6.9 with the defaults of that time.
    # A very heavy vehicle (semi truck: about 1.2 s, 0.5) may still need it: [steer_id] apply = true
    apply: bool = False
    window_s: float = 24.0
    dt: float = 0.05
    lag_min_s: float = 0.2
    lag_max_s: float = 2.0
    min_v: float = 1.0  # m/s: yaw rate / speed is noisy when too slow
    max_v: float = 12.0
    min_cmd_std: float = 0.02  # 1/m: the command must vary to be identifiable
    min_corr: float = 0.55
    min_pairs_s: float = 8.0  # at least this many seconds of valid pairs
    gap_s: float = 0.15  # sample point farther than this from the nearest log entry → invalid (gap in the data)
    every_s: float = 2.0
    alpha: float = 0.35  # smoothing
    lag_bounds: tuple = (0.3, 1.8)
    gain_bounds: tuple = (0.3, 2.0)


class SteerId:
    def __init__(self, cfg: SteerIdConfig | None = None) -> None:
        self.cfg = cfg or SteerIdConfig()
        self.buf: deque = deque()  # (t, nominal curvature right positive, actual curvature right positive)
        self.lag: float | None = None
        self.gain: float | None = None
        self.corr = 0.0
        self.n = 0  # number of accepted estimates
        self.t_last = -1e9

    def add(self, t: float, k_cmd: float, yaw_rate: float | None, v: float) -> None:
        """k_cmd: nominal curvature of the stick sent this tick (1/m, right
        positive); yaw_rate: measured yaw rate (rad/s, left positive)."""
        c = self.cfg
        if yaw_rate is None or not (c.min_v <= v <= c.max_v) or not math.isfinite(yaw_rate):
            return
        self.buf.append((t, float(k_cmd), -float(yaw_rate) / v))
        while self.buf and self.buf[0][0] < t - c.window_s:
            self.buf.popleft()

    def update(self, now: float) -> bool:
        """Estimate once every every_s; True if a new estimate was accepted (self.lag / self.gain updated)."""
        c = self.cfg
        if now - self.t_last < c.every_s or len(self.buf) < 20:
            return False
        self.t_last = now
        est = estimate(np.array(self.buf), c)
        if est is None:
            return False
        lag, gain, corr = est
        lag = min(max(lag, c.lag_bounds[0]), c.lag_bounds[1])
        gain = min(max(gain, c.gain_bounds[0]), c.gain_bounds[1])
        a = c.alpha if self.n else 1.0
        self.lag = lag if self.lag is None else (1 - a) * self.lag + a * lag
        self.gain = gain if self.gain is None else (1 - a) * self.gain + a * gain
        self.corr = corr
        self.n += 1
        return True


def estimate(rows: np.ndarray, c: SteerIdConfig) -> tuple[float, float, float] | None:
    """rows: N×3 (t, nominal curvature, actual curvature) → (delay s, gain, peak correlation); not enough data → None."""
    t = rows[:, 0]
    if t[-1] - t[0] < c.min_pairs_s + c.lag_max_s:
        return None
    grid = np.arange(t[0], t[-1], c.dt)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    near = np.minimum(np.abs(t[j] - grid), np.abs(t[j - 1] - grid))
    ok = near <= c.gap_s
    u = np.interp(grid, t, rows[:, 1])
    y = np.interp(grid, t, rows[:, 2])
    if float(np.std(u[ok])) < c.min_cmd_std:
        return None
    best = None
    for L in range(int(round(c.lag_min_s / c.dt)), int(round(c.lag_max_s / c.dt)) + 1):
        m = ok[:-L] & ok[L:]
        if m.sum() * c.dt < c.min_pairs_s:
            continue
        x, z = u[:-L][m], y[L:][m]
        sx, sz = float(np.std(x)), float(np.std(z))
        if sx < 1e-6 or sz < 1e-6:
            continue
        r = float(np.mean((x - x.mean()) * (z - z.mean())) / (sx * sz))
        if best is None or r > best[2]:
            best = (L * c.dt, float(np.sum(x * z) / np.sum(x * x)), r)
    if best is None or best[2] < c.min_corr:
        return None
    return best


@dataclass
class GainAdaptConfig:
    """Online steering-gain calibration while openpilot is engaged (the lane-keeping path: openpilot curvature → stick)."""
    bands: tuple = ((3.0, 8.0), (8.0, 12.0), (12.0, 20.0), (20.0, 45.0))  # m/s
    every_s: float = 3.0
    min_corr: float = 0.8
    lag_bounds: tuple = (0.2, 1.5)
    step_bounds: tuple = (0.8, 1.25)  # at most ±20–25% per update
    damping: float = 0.5  # new ratio = old ratio × estimate^damping
    scale_bounds: tuple = (0.6, 2.5)
    # How far one estimate can be trusted depends on how much openpilot steered (std of the requested curvature, 1/m).
    # 2026-12-20, 893 windows of 30 s from 39 drives against the drive's own reference: from 0.002 on it is typically 7–15 %
    # off and 2–4 % of the estimates are more than 1.5x off; 0.0015–0.002: 16 % and 7 %; below that 17–24 % are far off.
    min_cmd_std: float = 0.0015  # below: no estimate (straight road)
    strong_cmd_std: float = 0.002  # from here on the whole correction is made at once
    strong_step_bounds: tuple = (0.67, 1.5)


class GainAdapter:
    """Per speed band, estimate "actual curvature / requested curvature" (cross-correlation, delay 0.2–1.5 s) and pull that
    band's gain ratio towards 1: turning too much (> 1) → larger ratio → less stick for the same curvature. After each
    update the band's data is cleared (old data was driven with the old ratio).

    Why: the stick → curvature table was measured on one sedan; it is off for other vehicles (trucks, vans, sports cars) and
    other speed bands. 2026-11-21 logs: the GTA car turned 1.7× the request at 3–8 m/s and 1.2× at 8–20 m/s; another car
    0.94–1.04; the simulator 1.25–1.6× → overshoot in corners, drift into the next lane and stay there. openpilot's torqued
    does the same thing for torque-controlled cars.

    What one band learns goes to the bands that have not learned anything in this drive: a car needs nearly the same ratio at
    all speeds (correlation 0.96–0.98, typically 8–10 % apart). Replay of 67 drives, 2026-12-20, time spent turning more than
    1.4x the request: 36 % -> 15 %; cars that fit the table stay as they were."""

    def __init__(self, cfg: GainAdaptConfig | None = None) -> None:
        self.cfg = cfg or GainAdaptConfig()
        self.scales = [1.0] * len(self.cfg.bands)
        self.bufs: list[deque] = [deque() for _ in self.cfg.bands]
        self.t_last = -1e9
        self.n_updates = 0
        self.last_est: list = [None] * len(self.cfg.bands)
        self.needed: list[float | None] = [None] * len(self.cfg.bands)  # ratio this car needs (undamped), for GainMemory

    def reset(self) -> None:
        self.__init__(self.cfg)

    def _band(self, v: float) -> int | None:
        for i, (lo, hi) in enumerate(self.cfg.bands):
            if lo <= v < hi:
                return i
        return None

    def add(self, t: float, k_req: float, yaw_rate: float | None, v: float) -> None:
        """k_req: curvature openpilot wants (1/m, right positive); yaw_rate: measured yaw rate (rad/s, left positive)."""
        i = self._band(v)
        if i is None or yaw_rate is None or not math.isfinite(yaw_rate):
            return
        b = self.bufs[i]
        b.append((t, float(k_req), -float(yaw_rate) / max(v, 0.5)))
        while b and b[0][0] < t - 30.0:
            b.popleft()

    def update(self, now: float) -> bool:
        c = self.cfg
        if now - self.t_last < c.every_s:
            return False
        self.t_last = now
        changed = False
        for i, (lo, hi) in enumerate(c.bands):
            b = self.bufs[i]
            if len(b) < 60:
                continue
            icfg = SteerIdConfig(min_v=lo, max_v=hi, min_cmd_std=c.min_cmd_std, min_pairs_s=6.0,
                                 lag_min_s=c.lag_bounds[0], lag_max_s=c.lag_bounds[1], gap_s=0.25)
            rows = np.array(b)
            est = estimate(rows, icfg)
            if est is None:
                continue
            lag, gain, corr = est
            self.last_est[i] = (round(lag, 2), round(gain, 2), round(corr, 2))
            if corr < c.min_corr or not (c.lag_bounds[0] < lag < c.lag_bounds[1]) or gain <= 0:
                continue
            need = min(max(self.scales[i] * gain, c.scale_bounds[0]), c.scale_bounds[1])
            self.needed[i] = need if self.needed[i] is None else math.sqrt(self.needed[i] * need)
            strong = float(np.std(rows[:, 1])) >= c.strong_cmd_std
            lo_s, hi_s = c.strong_step_bounds if strong else c.step_bounds
            step = min(max(gain, lo_s), hi_s) ** (1.0 if strong else c.damping)
            new = min(max(self.scales[i] * step, c.scale_bounds[0]), c.scale_bounds[1])
            if abs(new - self.scales[i]) > 1e-3:
                self.scales[i] = new
                changed = True
            b.clear()  # data from here on is driven with the new ratio
        if changed:
            self.n_updates += 1
            known = [math.log(s) for s, n in zip(self.scales, self.needed) if n is not None]
            for i, n in enumerate(self.needed):
                if n is None:
                    self.scales[i] = math.exp(sum(known) / len(known))
                    self.bufs[i].clear()
        return changed

    def scale(self, v: float) -> float:
        """Gain ratio at speed v (linear interpolation between band centres)."""
        centers = [0.5 * (lo + hi) for lo, hi in self.cfg.bands]
        return float(np.interp(v, centers, self.scales))


@dataclass
class TurnBiasConfig:
    """Constant part of the steering error while openpilot is engaged: the car turns to one side against the request."""
    # Time constant; 5-60 s tried, shorter ones weave when the gain is wrong as well. 2026-12-24 (D309): 12 -> 8 s. On banked
    # roads the pull changes sign from one curve to the next (I-297 west of Millport: -1.3..-1.9 /km in the left curve, +1.0..+1.3
    # after the right one, 20 s apart), and 12 s was too slow. Replay of 255 drives (5 s turning error) 0.663 -> 0.645, each
    # of the 9 drives with a strong pull better; 6 s was better still but weaves 0.20 m in the closed-loop test (8 s: 0.08 m).
    tau_s: float = 8.0
    lag_s: float = 1.0  # the car follows the stick this much later
    limit: float = 0.0008  # largest correction, 1/m
    min_v: float = 8.0  # m/s; below: keep the value, do not learn
    fade_v: float = 4.0  # m/s; the correction fades out between min_v and this speed
    max_yaw: float = 0.25  # rad/s; more is a collision or a wrong reading
    settle_s: float = 2.0  # after openpilot took over, before learning starts
    # Part of the error that grows with the curve (2026-12-25, D323): on I-297 the car turned 20-30 % more than asked in
    # curves of both directions (banked roads), and the constant part alone sat at its limit in left curves, then pushed the
    # wrong way after the next right curve (D312). Learned only in curves of at least curve_min, fast, per drive.
    # Replay of 200 drives (5 s turning error, as for tau_s): 0.644 -> 0.608, 113 drives better, 30 worse (D309/D317 worse,
    # D306/D315/D318/D319 much better); 2 s was better still (0.601) but faster learning is riskier with the 1 s delay.
    # Over 156 drives the learned value centres on 0 (quartiles -0.09 / +0.05), at the limit 4 % of the time.
    curve_tau_s: float = 3.0  # 0 = off
    curve_min: float = 0.0015  # 1/m
    curve_limit: float = 0.2  # largest share of the request taken off or added
    # 2026-12-25 (D333): a semi truck overtaking close on the left filled half the picture and openpilot's camera odometry read
    # it as a 0.13-0.16 rad/s right turn for ~0.8 s at 30 km/h (stick: small left; the picture: straight). The error, 15-23 /km,
    # was 20x the limit and filled the whole correction in 0.5 s; it then pushed the car 1.1-1.4 m left onto the lane line for
    # 10 s, beside that truck. A real pull is 0.3-1.9 /km. Each reading now counts at most err_clip, and readings beyond
    # err_skip (no car turns that far off its request) not at all. Closed-loop simulation with such a spike: 0.74 -> 0.28 m
    # (0.98 -> 0.37 m when openpilot pulls back weakly), real pulls of 0.35 and 1.0 /km unchanged; causal replay of D333: the
    # value at 12 s 0.77 -> 0.32 /km. Replay of 184 drives since 12-21 (which scores against the same odometry, false turns
    # included): 0.511 -> 0.512. Live, 32 jumps of >= 0.4 /km within 1 s while driving in 281 drives.
    err_clip: float = 0.003  # 1/m
    err_skip: float = 0.010  # 1/m


class TurnBias:
    """What GainAdapter cannot see: it compares how request and turning vary, so a constant error stays. The car then runs along
    one side of the lane, because only an offset makes openpilot ask for enough to balance it.

    2026-12-20, D53-D60: the car turned up to 0.39 1/km more to one side than requested (our yaw rate agrees with the compass on
    the minimap within 0.1), and this explains where it sat in the lane (correlation 0.80 over 183 windows of 10 s; D60:
    0.43 m right of the middle, 9 % of the time on the line). Real cars have the same loop in the steering rack.
    Replay: turning error over 5 s 0.66 -> 0.57 1/km, mean per drive 0.17 -> 0.02, none of 18 drives worse."""

    def __init__(self, cfg: TurnBiasConfig | None = None) -> None:
        self.cfg = cfg or TurnBiasConfig()
        self.reset()

    def reset(self) -> None:
        self.value = 0.0  # 1/m, right positive: how much more than asked the car turns to the right
        self.gain = 0.0  # share of the request the car turns too much in curves (both directions)
        self.asked: deque = deque()
        self.t0 = self.t_add = -1e9

    def add(self, t: float, k_req: float, yaw_rate: float | None, v: float) -> None:
        """k_req: curvature openpilot wants (1/m, right positive); yaw_rate: measured (rad/s, left positive)."""
        c = self.cfg
        if t - self.t_add > 1.0:  # openpilot was not driving: start again
            self.reset()
            self.t0 = t
        dt, self.t_add = min(t - self.t_add, 0.2), t
        self.asked.append((t, float(k_req)))
        while len(self.asked) > 1 and self.asked[1][0] <= t - c.lag_s:
            self.asked.popleft()
        if t - self.t0 < c.settle_s or v < c.min_v or yaw_rate is None or not math.isfinite(yaw_rate) or abs(yaw_rate) > c.max_yaw:
            return
        a = self.asked[0][1]
        err = -yaw_rate / v - a
        if abs(err) > c.err_skip:  # a wrong yaw reading (D333) or a slide, not the car's steering
            return
        # The request sent already contains the correction, so what is left is added up (not averaged)
        if c.curve_tau_s > 0.0 and abs(a) > c.curve_min:
            self.gain = min(c.curve_limit, max(-c.curve_limit, self.gain + max(-1.0, min(1.0, err / a)) * dt / c.curve_tau_s))
        e = max(-c.err_clip, min(c.err_clip, err))
        self.value = min(c.limit, max(-c.limit, self.value + e * dt / c.tau_s))

    def correction(self, v: float, k_req: float = 0.0) -> float:
        """To subtract from openpilot's curvature (1/m); k_req: the curvature openpilot asks for now."""
        c = self.cfg
        return (self.value + self.gain * k_req) * max(0.0, min(1.0, (v - c.fade_v) / (c.min_v - c.fade_v)))


def gain_key(profile: str, deadzone: float, edge_below: float) -> str:
    """Entry in steer_gain.json. A learned ratio only holds for the stick edge it was learned with: 2026-12-20, with the edge at
    0.240 instead of 0.231 the small car seemed to need 1.4-1.9, with 0.231 1.0-1.35."""
    return f"{profile}@{max(0.0, deadzone - edge_below):.3f}"


class GainMemory:
    """Steering gain from earlier drives, so that a car does not have to be learned from 1.0 after every start.

    2026-12-20: the small test car turned 1.6-2.2x the request in every drive, but learning started from 1.0 each time and took
    minutes; in D46 the first step came after 50 s, when the car was already cutting the inside of a ramp. It left the road.

    Another car may be in use at the next start. Only the shape of our own car in the chase picture (width / height) can tell:
    it separates the pickup (33 of 34 drives) but not two cars of similar shape (63 of 116 drives matched). Hence:
    - nothing is used before the shape has been measured min_n times and agrees within tol;
    - only the square root is used (1.7 -> 1.3). Same car: 1.3x instead of 1.7x the request. Wrong car that needs 1.0: 0.77x.
      GainAdapter goes on learning from there either way."""

    min_n, every_s, tol, v_min = 12, 0.5, 0.08, 2.0
    presume_tol = 0.15  # one remembered box instead of 12 measurements; the pickup and the small car are 0.27 apart

    def __init__(self, path: Path | None, key: str) -> None:
        self.path, self.key = path, key
        self.restart()

    def restart(self) -> None:
        """Start of a drive, or perhaps another car: measure the shape again."""
        self.samples: list[float] = []
        self.shape: float | None = None
        self.t_last = -1e9
        self.saved = self._read()
        self.matched = False
        self.presumed: list[float] | None = None  # ratios put in at the start, not confirmed by the shape yet

    def _read(self) -> tuple[list[float], float] | None:
        try:
            d = json.loads(self.path.read_text())[self.key]
            scales, shape = [float(x) for x in d["scales"]], float(d["shape"])
        except (AttributeError, OSError, ValueError, KeyError, TypeError):
            return None
        return (scales, shape) if all(0.5 <= x <= 2.6 for x in scales) and 0.1 < shape < 5.0 else None

    def presume(self, box: tuple[float, float, float, float], ga: GainAdapter) -> bool:
        """The drive starts with the camera height and the place in the picture (box) of the last vehicle: with its steering ratios as
        well, if they were learned with a car of that shape. see() confirms them or takes them back.

        2026-12-28 (D378): the pickup turned 0.58-0.67x the request in the first curve and drifted 3 m to the outside; its 0.74 was
        known, but only came in after 13 s of driving, and only above 43 km/h. Here all bands get it (see GainAdapter)."""
        w, h = box[2] - box[0], box[3] - box[1]
        if self.shape is not None or self.saved is None or len(self.saved[0]) != len(ga.scales) or w <= 0.0 or h <= 0.0 \
                or abs(w / h / self.saved[1] - 1.0) > self.presume_tol:
            return False
        known = [math.log(x) for x in self.saved[0] if x != 1.0]
        if not known:
            return False
        rest = math.exp(0.5 * sum(known) / len(known))
        self.presumed = [rest if x == 1.0 else math.sqrt(x) for x in self.saved[0]]
        ga.scales = list(self.presumed)
        return True

    def see(self, t: float, v: float, box: tuple[float, float, float, float] | None, ga: GainAdapter) -> bool:
        """box: our own car in the picture (EgoCarFinder.whole). True once, when remembered ratios were put into ga."""
        if self.shape is not None or box is None or v < self.v_min or t - self.t_last < self.every_s:
            return False
        self.t_last = t
        w, h = box[2] - box[0], box[3] - box[1]
        if w <= 0.0 or h <= 0.0:
            return False
        self.samples.append(w / h)
        if len(self.samples) < self.min_n:
            return False
        self.shape = float(np.median(self.samples))
        if self.saved is None or len(self.saved[0]) != len(ga.scales) or abs(self.shape / self.saved[1] - 1.0) > self.tol:
            if self.presumed is not None:  # another car after all
                for i, x in enumerate(self.presumed):
                    if ga.needed[i] is None and ga.scales[i] == x:
                        ga.scales[i] = 1.0
                        ga.bufs[i].clear()
            return False
        self.matched = True
        if self.presumed is not None:
            return False  # already in use
        used = False
        for i, x in enumerate(self.saved[0]):
            if ga.needed[i] is None and x != 1.0:  # a band already learned in this drive knows better
                ga.scales[i] = math.sqrt(x)
                ga.bufs[i].clear()
                used = True
        return used

    def save(self, ga: GainAdapter) -> None:
        """After ga learned something. Keeps what the car needs, not the half-way ratio in use."""
        if self.path is None or self.shape is None:
            return
        old = self.saved[0] if self.matched and self.saved else [1.0] * len(ga.scales)
        new = [o if n is None else n if o == 1.0 else math.sqrt(o * n) for o, n in zip(old, ga.needed)]
        if all(x == 1.0 for x in new):
            return
        try:
            d = json.loads(self.path.read_text()) if self.path.exists() else {}
        except (OSError, ValueError):
            d = {}
        d = d if isinstance(d, dict) else {}
        d[self.key] = {"scales": [round(x, 3) for x in new], "shape": round(self.shape, 3)}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(d))
        except OSError:
            pass
