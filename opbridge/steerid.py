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

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SteerIdConfig:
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
    scale_bounds: tuple = (0.6, 1.8)


class GainAdapter:
    """Per speed band, estimate "actual curvature / requested curvature" (cross-correlation, delay 0.2–1.5 s) and pull that
    band's gain ratio towards 1: turning too much (> 1) → larger ratio → less stick for the same curvature. After each
    update the band's data is cleared (old data was driven with the old ratio).

    Why: the stick → curvature table was measured on one sedan; it is off for other vehicles (trucks, vans, sports cars) and
    other speed bands. 2026-11-21 logs: the GTA car turned 1.7× the request at 3–8 m/s and 1.2× at 8–20 m/s; another car
    0.94–1.04; the simulator 1.25–1.6× → overshoot in corners, drift into the next lane and stay there. openpilot's torqued
    does the same thing for torque-controlled cars."""

    def __init__(self, cfg: GainAdaptConfig | None = None) -> None:
        self.cfg = cfg or GainAdaptConfig()
        self.scales = [1.0] * len(self.cfg.bands)
        self.bufs: list[deque] = [deque() for _ in self.cfg.bands]
        self.t_last = -1e9
        self.n_updates = 0
        self.last_est: list = [None] * len(self.cfg.bands)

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
            icfg = SteerIdConfig(min_v=lo, max_v=hi, min_cmd_std=0.002, min_pairs_s=6.0,
                                 lag_min_s=c.lag_bounds[0], lag_max_s=c.lag_bounds[1], gap_s=0.25)
            est = estimate(np.array(b), icfg)
            if est is None:
                continue
            lag, gain, corr = est
            self.last_est[i] = (round(lag, 2), round(gain, 2), round(corr, 2))
            if corr < c.min_corr or not (c.lag_bounds[0] < lag < c.lag_bounds[1]) or gain <= 0:
                continue
            step = min(max(gain, c.step_bounds[0]), c.step_bounds[1]) ** c.damping
            new = min(max(self.scales[i] * step, c.scale_bounds[0]), c.scale_bounds[1])
            if abs(new - self.scales[i]) > 1e-3:
                self.scales[i] = new
                changed = True
            b.clear()  # data from here on is driven with the new ratio
        if changed:
            self.n_updates += 1
        return changed

    def scale(self, v: float) -> float:
        """Gain ratio at speed v (linear interpolation between band centres)."""
        centers = [0.5 * (lo + hi) for lo, hi in self.cfg.bands]
        return float(np.interp(v, centers, self.scales))
