"""Lateral control: pure pursuit in curvature space + path-curvature feedforward -> stick X.

Inputs can be (in priority order):
  1. Desired curvature straight from the model (openpilot desiredCurvature, already lag-compensated)
  2. Ego-frame path path_xy (x forward, y left) -> pure pursuit
  3. Lane (lateral offset, heading, curvature) -> converted to a quadratic path -> pure pursuit
  4. Heading error only (minimap) -> converted to curvature using the lookahead distance
Output steer ∈ [-1, 1] (+ = right), with lateral acceleration/jerk limits, stick slew-rate limit and inverse deadzone compensation applied.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .vehicle import GainTable


@dataclass
class LateralConfig:
    t_lookahead_s: float = 0.9  # lookahead time (0.8–1.0 s with lag compensation; 1.3–1.6 s recommended without it)
    l_min_m: float = 8.0
    l_max_m: float = 45.0
    k_fb: float = 0.7  # feedback weight on the lookahead point (when feedforward is used)
    theta_loop_s: float = 0.25  # total dead time from command to visible effect (overridden by latency_test measurement)
    theta_cmd_s: float = 0.10  # the part of it from "command sent -> game car starts responding"
    smooth_s: float = 0.22  # game steering smoothing time constant
    compensate_lag: bool = True  # predict the ego pose at command-effect time from command history (Smith-predictor style)
    max_lat_accel: float = 6.0  # m/s² (game cars have high grip; comfort is left to the longitudinal curve speed limit)
    max_lat_jerk: float = 8.0  # m/s³
    max_curvature: float = 0.2  # 1/m
    stick_slew_per_s: float = 3.0  # at most 3 full strokes per second
    stick_max: float = 1.0
    deadzone: float = 0.0  # game stick deadzone (0..1), inverse-compensated
    # Inverse curve for a nonlinear stick: [[stick, steering effect ratio], ...], effect ratio = steady-state curvature at that stick ÷ full-lock curvature (0..1, increasing).
    # GTA6's left stick barely steers on small deflections (measured with tools/steer_cal.py). When set, gains(v) means "full-lock curvature" and replaces deadzone.
    steer_curve: list = field(default_factory=list)
    dither: bool = False  # sigma-delta dithering for sub-step resolution
    dither_step: float = 1.0 / 127.0
    min_speed_mps: float = 1.0  # below this speed, skip the lateral acceleration limit conversion
    gains: GainTable = field(default_factory=GainTable)


@dataclass
class LateralDebug:
    mode: str = "none"
    lookahead_m: float = 0.0
    k_target: float = 0.0
    k_pp: float = 0.0
    k_ff: float = 0.0
    k_cmd: float = 0.0
    gain: float = 0.0
    target_xy: tuple[float, float] | None = None


def path_point_at_arclength(path_xy: np.ndarray, s: float) -> tuple[float, float] | None:
    """Point at arc length s along the path (the path starts near the ego car)."""
    if path_xy is None or len(path_xy) < 2:
        return None
    p = np.asarray(path_xy, dtype=np.float64)
    p = p[p[:, 0] > -1.0]  # drop points behind the car
    if len(p) < 2:
        return None
    seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if s >= cum[-1]:
        # beyond the path length: extrapolate along the last segment's direction
        d = p[-1] - p[-2]
        n = np.hypot(*d)
        if n < 1e-6:
            return float(p[-1, 0]), float(p[-1, 1])
        extra = s - cum[-1]
        q = p[-1] + d / n * extra
        return float(q[0]), float(q[1])
    i = int(np.searchsorted(cum, s) - 1)
    i = max(0, min(i, len(seg) - 1))
    t = 0.0 if seg[i] < 1e-9 else (s - cum[i]) / seg[i]
    q = p[i] + (p[i + 1] - p[i]) * t
    return float(q[0]), float(q[1])


def path_curvature_at(path_xy: np.ndarray, s: float, window_m: float = 6.0) -> float:
    """Three-point estimate of the path curvature near arc length s (left positive)."""
    a = path_point_at_arclength(path_xy, max(0.0, s - window_m))
    b = path_point_at_arclength(path_xy, s)
    c = path_point_at_arclength(path_xy, s + window_m)
    if a is None or b is None or c is None:
        return 0.0
    return three_point_curvature(a, b, c)


def three_point_curvature(a, b, c) -> float:
    ax, ay = a
    bx, by = b
    cx, cy = c
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    d_ab = math.hypot(bx - ax, by - ay)
    d_bc = math.hypot(cx - bx, cy - by)
    d_ca = math.hypot(ax - cx, ay - cy)
    den = d_ab * d_bc * d_ca
    if den < 1e-9:
        return 0.0
    return 2.0 * cross / den


def lane_to_path(offset_m: float, heading_rad: float, curvature: float, length_m: float = 60.0, n: int = 31) -> np.ndarray:
    """Lane center line (relative to ego): y(x) = offset + tan(heading)·x + ½·κ·x²."""
    x = np.linspace(0.0, length_m, n)
    y = offset_m + math.tan(heading_rad) * x + 0.5 * curvature * x * x
    return np.stack([x, y], axis=1)


def pure_pursuit_curvature(x: float, y: float) -> float:
    d2 = x * x + y * y
    if d2 < 1e-6:
        return 0.0
    return 2.0 * y / d2


def transform_path(path_xy: np.ndarray, dx: float, dy: float, dpsi: float) -> np.ndarray:
    """Transform a path from the old frame into the new ego frame after a displacement (dx, dy) and rotation dpsi."""
    p = np.asarray(path_xy, dtype=np.float64)
    c, s = math.cos(dpsi), math.sin(dpsi)
    qx, qy = p[:, 0] - dx, p[:, 1] - dy
    return np.stack([c * qx + s * qy, -s * qx + c * qy], axis=1)


class LagCompensator:
    """Predict the ego displacement from "the game time the frame shows" to "the time the command sent now takes effect", using command history.

    Timeline: the frame finishes decoding at t_capture and shows game time t_g = t_capture − θ_vid,
    where θ_vid = θ_loop − θ_cmd (video pipeline latency); a command sent now takes effect at t_e = now + θ_cmd.
    Model of the car's actual curvature: κ_act(t) = first-order smoothing(τ = smooth_s)( k_cmd(t − θ_cmd) ).
    Integrating at constant speed v over [t_g, t_e] gives (dx, dy, dψ).
    """

    def __init__(self, cfg: LateralConfig) -> None:
        self.cfg = cfg
        self.hist: deque[tuple[float, float]] = deque(maxlen=900)  # (t_send_s, k_cmd)

    def reset(self) -> None:
        self.hist.clear()

    def record(self, t_s: float, k_cmd: float) -> None:
        self.hist.append((t_s, k_cmd))

    def predict(self, t_now_s: float, t_capture_s: float, v: float, dt: float = 1 / 120) -> tuple[float, float, float]:
        c = self.cfg
        if not self.hist:
            return 0.0, 0.0, 0.0
        theta_vid = max(0.0, c.theta_loop_s - c.theta_cmd_s)
        t_g = t_capture_s - theta_vid
        t_e = t_now_s + c.theta_cmd_s
        if t_e <= t_g:
            return 0.0, 0.0, 0.0
        times = np.fromiter((h[0] for h in self.hist), float, len(self.hist))
        ks = np.fromiter((h[1] for h in self.hist), float, len(self.hist))
        t0 = t_g - 4.0 * max(c.smooth_s, 0.05)  # let the smoother settle first
        grid = np.arange(t0, t_e, dt)
        idx = np.searchsorted(times, grid - c.theta_cmd_s, side="right") - 1
        k_in = np.where(idx >= 0, ks[np.clip(idx, 0, None)], 0.0)
        a = dt / max(c.smooth_s, 1e-3)
        kappa = k_in[0]
        x = y = psi = 0.0
        for t, k in zip(grid, k_in):
            kappa += (k - kappa) * a
            if t >= t_g:
                psi += v * kappa * dt
                x += v * math.cos(psi) * dt
                y += v * math.sin(psi) * dt
        return x, y, psi


class LateralController:
    def __init__(self, cfg: LateralConfig | None = None) -> None:
        self.cfg = cfg or LateralConfig()
        self.lag = LagCompensator(self.cfg)
        self.k_prev = 0.0
        self.u_prev = 0.0
        self._dither_acc = 0.0
        self.debug = LateralDebug()

    def reset(self) -> None:
        self.k_prev = 0.0
        self.u_prev = 0.0
        self._dither_acc = 0.0
        self.lag.reset()

    def target_curvature(
        self,
        v: float,
        *,
        curvature: float | None = None,
        path_xy: np.ndarray | None = None,
        lane: tuple[float, float, float] | None = None,
        heading_err: float | None = None,
        t_now_s: float | None = None,
        t_capture_s: float | None = None,
    ) -> tuple[float, str]:
        """Compute the target curvature (left positive) from the available inputs. Returns (κ, mode).

        When t_now_s / t_capture_s (time.monotonic seconds) are given and compensate_lag is set,
        the path and heading are first transformed into the predicted ego frame at command-effect time.
        """
        c = self.cfg
        v_eff = max(v, 1.0)
        la = float(np.clip(c.t_lookahead_s * v_eff, c.l_min_m, c.l_max_m))
        self.debug.lookahead_m = la
        if curvature is not None and math.isfinite(curvature):
            return float(curvature), "curvature"  # the model already handles delay itself (expected-delay input)
        comp = c.compensate_lag and t_now_s is not None and t_capture_s is not None
        dx = dy = dpsi = 0.0
        if comp:
            dx, dy, dpsi = self.lag.predict(t_now_s, t_capture_s, v)
        if path_xy is None and lane is not None:
            path_xy = lane_to_path(*lane)
        if path_xy is not None and len(path_xy) >= 2:
            if comp:
                path_xy = transform_path(path_xy, dx, dy, dpsi)
            tgt = path_point_at_arclength(path_xy, la)
            if tgt is not None:
                self.debug.target_xy = tgt
                k_pp = pure_pursuit_curvature(*tgt)
                k_path_la = path_curvature_at(path_xy, la)
                s_ff = v_eff * (c.smooth_s if comp else c.theta_loop_s + c.smooth_s)
                k_ff = path_curvature_at(path_xy, min(la, s_ff) + 0.1)
                self.debug.k_pp, self.debug.k_ff = k_pp, k_ff
                k = k_ff + c.k_fb * (k_pp - k_path_la)
                return k, "path"
        if heading_err is not None and math.isfinite(heading_err):
            # lookahead point in the direction of the heading error at distance la: κ = 2 sin(α) / la
            k = 2.0 * math.sin(heading_err - dpsi) / la
            self.debug.k_pp = k
            return k, "heading"
        return 0.0, "none"

    def update(self, v: float, dt: float, k_target: float, t_now_s: float | None = None) -> float:
        """Target curvature -> stick steer (+ = right). When t_now_s is given, records it in the lag-compensation command history."""
        c = self.cfg
        v_eff = max(v, c.min_speed_mps)
        # curvature limits: lateral acceleration, absolute cap
        k_lim = min(c.max_curvature, c.max_lat_accel / (v_eff * v_eff))
        k = float(np.clip(k_target, -k_lim, k_lim))
        # jerk limit (rate of change of curvature)
        dk_max = c.max_lat_jerk / (v_eff * v_eff) * dt
        k = float(np.clip(k, self.k_prev - dk_max, self.k_prev + dk_max))
        self.k_prev = k
        if t_now_s is not None:
            self.lag.record(t_now_s, k)
        g = max(c.gains(v), 1e-4)
        u = -k / g  # curvature left-positive -> stick negative (left)
        if c.steer_curve:
            u = self.inverse_curve(u)
        # inverse deadzone compensation
        elif c.deadzone > 0.0 and abs(u) > 1e-4:
            u = math.copysign(c.deadzone + (1.0 - c.deadzone) * min(1.0, abs(u)), u)
        u = float(np.clip(u, -c.stick_max, c.stick_max))
        # stick slew-rate limit
        du = c.stick_slew_per_s * dt
        u = float(np.clip(u, self.u_prev - du, self.u_prev + du))
        self.u_prev = u
        if c.dither:
            u = self._sigma_delta(u)
        self.debug.k_target, self.debug.k_cmd, self.debug.gain = k_target, k, g
        return u

    def inverse_curve(self, effect: float) -> float:
        """Desired steering effect ratio (signed) -> stick, looked up inversely from steer_curve (linear interpolation)."""
        pts = sorted((float(a), float(b)) for a, b in self.cfg.steer_curve)
        sticks = np.array([0.0] + [a for a, _ in pts if a > 0.0])
        effects = np.array([0.0] + [b for a, b in pts if a > 0.0])
        effects = np.maximum.accumulate(effects)  # guarantee it is increasing
        mag = min(abs(effect), float(effects[-1]))
        if mag < 1e-6:
            return 0.0
        # skip the zero-effect stretch (deadzone): interpolate from "the last stick value whose effect is still 0"
        i0 = int(np.nonzero(effects <= 1e-9)[0][-1])
        u = float(np.interp(mag, effects[i0:], sticks[i0:]))
        return math.copysign(u, effect)

    def _sigma_delta(self, u: float) -> float:
        """First-order sigma-delta: quantize to dither_step, feed back the accumulated error; the mean equals the input."""
        step = self.cfg.dither_step
        target = u + self._dither_acc
        q = round(target / step) * step
        self._dither_acc = target - q
        return float(np.clip(q, -1.0, 1.0))
