"""Game measurements (vision speed, yaw rate) → openpilot simulator state: speed, IMU, GPS, simulated steering angle.

openpilot coordinate conventions:
  Road (calib) and device frames are both x forward, y right, z down; device_from_calib = rot_from_euler(rpyCalib).
  The chase camera looks down → rpyCalib pitch is positive (verified: +9.3° → horizon at y = 379.5 in the 1208 buffer).
  locationd converts sensor readings to the device frame: device = [-v[2], -v[1], -v[0]] (same for accelerometer and gyro).
  The accelerometer measures specific force: at rest and level,
  device = [0, 0, -9.81] (pose_kf: h = R·[0,0,-g] + a + ω×v + bias).
No openpilot dependency; unit tests call it directly.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

G = 9.81


def rot_pitch(theta: float) -> np.ndarray:
    """Same as openpilot rot_from_euler([0, θ, 0]) (device_from_calib, pitch only)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _to_sensor(d: np.ndarray) -> list[float]:
    # locationd: device = [-v2, -v1, -v0] → v = [-d2, -d1, -d0]
    return [float(-d[2]), float(-d[1]), float(-d[0])]


def imu_sensor_vectors(a_long: float, v: float, yaw_rate_left: float, pitch_rad: float) -> tuple[list[float], list[float]]:
    """Return (accelerometer.acceleration.v, gyroscope.gyroUncalibrated.v).

    a_long: longitudinal acceleration (m/s², forward positive); yaw_rate_left: yaw rate (rad/s, left turn positive).
    Specific force (road frame, y right) = [a, −v·r, −g]: centripetal acceleration
    points left in a left turn; angular velocity (z down) = [0, 0, −r].
    """
    R = rot_pitch(pitch_rad)
    f_road = np.array([a_long, -v * yaw_rate_left, -G])
    w_road = np.array([0.0, 0.0, -yaw_rate_left])
    return _to_sensor(R @ f_road), _to_sensor(R @ w_road)


def gyro_from_camodo(rot_calib, pitch_rad: float) -> tuple[list[float], float]:
    """openpilot's own camera-odometry angular velocity (cameraOdometry.rot,
    calib frame rad/s) → (gyro reading, yaw rate left positive).

    locationd compares the gyro's device z with camera odometry (device_from_calib
    @ rot) and drops the gyro when they differ by more than 30×std;
    an optical-flow yaw rate that disagrees with the model →
    locationdTemporaryError. Sending back the model's own rotation → the two agree.
    """
    w_dev = rot_pitch(pitch_rad) @ np.asarray(rot_calib, dtype=float)
    return _to_sensor(w_dev), -float(rot_calib[2])


class SpeedCrossCheck:
    """Cross-check optical-flow speed against the model's camera-odometry speed (cameraOdometry.trans[0]).

    The two differ in scale (measured at dusk: odometry/flow median 0.81, p10–p90 0.59–1.27), so a rolling ratio is kept;
    flow differing from "odometry ÷ ratio" by more than max(abs_tol, rel_tol·v)
    → treated as a flow outlier and replaced by the converted odometry value.
    """

    def __init__(self, n: int = 200, abs_tol: float = 2.5, rel_tol: float = 0.35, min_v: float = 3.0,
                 mode: str = "legacy", max_std: float = 1.0, co_n: int = 5, co_rel: float = 0.15) -> None:
        """mode: legacy (use odometry when flow and odometry disagree too much), strict
        (odometry must also be steady before it replaces flow), off (flow only).

        2026-11-30 real car: odometry (cameraOdometry.trans[0]) is far noisier than
        flow, frame-to-frame jumps p99 11.5 m/s (flow 0.4); at a steady ~60 km/h
        it read 0.9, 14, 23, 74, 82 km/h, yet legacy mode replaced 7–11% of frames with it → noise injected into the speed.
        strict: counts only if transStd < max_std and it is within max(1.5
        m/s, co_rel·median) of the median of its own last co_n frames."""
        self.ratios: deque = deque(maxlen=n)
        self.abs_tol, self.rel_tol, self.min_v = abs_tol, rel_tol, min_v
        self.mode, self.max_std, self.co_rel = mode, max_std, co_rel
        self.co_recent: deque = deque(maxlen=co_n)
        self.replaced = 0
        self.rejected = 0  # strict: times odometry was unsteady and not used

    def co_trusted(self, v_co: float, v_co_std: float | None) -> bool:
        self.co_recent.append(v_co)
        if self.mode != "strict":
            return True
        if v_co_std is not None and math.isfinite(v_co_std) and v_co_std >= self.max_std:
            return False
        if len(self.co_recent) < self.co_recent.maxlen:
            return False
        med = float(np.median(self.co_recent))
        return abs(v_co - med) <= max(1.5, self.co_rel * abs(med))

    def ratio(self) -> float:
        return float(np.median(self.ratios)) if len(self.ratios) >= 20 else 1.0

    def check(self, v_flow: float | None, v_co: float | None, v_co_std: float | None = None) -> float | None:
        if self.mode == "off" or v_co is None or not math.isfinite(v_co):
            return v_flow
        if not self.co_trusted(v_co, v_co_std):
            self.rejected += 1
            return v_flow
        r = self.ratio()
        v_co_s = max(0.0, v_co) / max(r, 1e-3)
        if v_flow is None:
            return v_co_s if len(self.ratios) >= 20 else None
        if v_flow > self.min_v and v_co > self.min_v * 0.5:
            ok = abs(v_flow - v_co_s) <= max(self.abs_tol, self.rel_tol * v_co_s)
            if ok:
                self.ratios.append(v_co / v_flow)
                return v_flow
            self.replaced += 1
            return v_co_s
        return v_flow


class SpeedFilter:
    """Same as opgta6/app/perception.py: a median removes single-shot outliers,
    then the rate of change is limited (speed cannot jump instantly)."""

    def __init__(self, median_n: int = 5, max_accel: float = 8.0) -> None:
        self.hist: deque = deque(maxlen=max(1, median_n))
        self.max_accel = max_accel
        self.v: float | None = None
        self.t: float | None = None

    def reset(self) -> None:
        self.hist.clear()
        self.v = self.t = None

    def update(self, v_raw: float, t: float, a_bounds: tuple[float, float] | None = None) -> float:
        """a_bounds = physically possible acceleration range over this interval
        (derived from the pedals, see accel_bounds); None = ±max_accel."""
        self.hist.append(max(0.0, float(v_raw)))
        vm = float(np.median(self.hist))
        if self.v is None or self.t is None:
            self.v = vm
        else:
            dt = min(0.5, max(1e-3, t - self.t))
            lo, hi = a_bounds if a_bounds is not None else (-self.max_accel, self.max_accel)
            self.v += float(np.clip(vm - self.v, lo * dt, hi * dt))
            self.v = max(0.0, self.v)
        self.t = t
        return self.v


def accel_bounds(thr: float, brk: float) -> tuple[float, float]:
    """Pedals we sent → the acceleration range (m/s²) the car "could" have over this interval.

    Flow / odometry speed jumps around in GTA (chase camera spring arm, textureless road, big vehicles alongside):
    the measured speed rising while braking → SpeedTracker brakes harder
    → positive feedback (2026-11-20 measured: false speed 45 → 80 km/h).
    Physically: braking cannot accelerate; with no throttle at most a slight roll downhill;
    with throttle, the upper bound scales with the throttle (R2 0.35 ≈ 3.5–4 m/s²).
    Deceleration is pedal-limited too (2026-11-20 low-speed city measurement: with a light L2 0.13, flow said 11.7 →
    0.8 km/h in 0.6 s, actual deceleration only ~2.6 m/s²; speed tracking thought the car
    had stopped and pushed throttle to 0.6 → lurch → brake again → stop-and-go every 1–2 s):
      throttle on −2 (drag), coasting −3 (engine braking 1.5 plus margin), braking −(2.5 + 1.5·L2/0.12), at most −9.
    In a crash the real speed drops to zero at once and the estimate catches up
    about 1 s later: overestimating → AEB TTC errs conservative, acceptable."""
    if brk > 0.05:
        return -min(9.0, 2.5 + 1.5 * brk / 0.12), 0.3
    if thr < 0.05:
        return -3.0, 0.8
    return -2.0, min(6.0, 1.0 + 10.0 * thr)


@dataclass
class GameMotion:
    """Current vehicle motion estimate (written by the camera thread, read by the main loop)."""

    valid: bool = False
    v: float = 0.0  # m/s
    a: float = 0.0  # m/s² (filtered dv/dt)
    yaw_rate: float = 0.0  # rad/s, left positive
    t: float = 0.0  # time of the last update (seconds, monotonic clock)
    heading: float = 0.0  # integrated heading (rad), only for fake GPS
    x: float = 0.0
    y: float = 0.0


class MotionEstimator:
    """Optical-flow measurements → filtered speed, acceleration, yaw rate; also integrates planar position (fake GPS)."""

    def __init__(self, median_n: int = 5, max_accel: float = 8.0, tau_a: float = 0.6, tau_yaw: float = 0.15,
                 stale_s: float = 0.5, a_limit: float = 3.5) -> None:
        self.speed = SpeedFilter(median_n, max_accel)
        self.tau_a, self.tau_yaw, self.stale_s = tau_a, tau_yaw, stale_s
        # longitudinal value for the synthetic accelerometer: the derivative of the speed estimate is mostly noise;
        # openpilot asks for at most +2 / −3.5 m/s², so spikes beyond a_limit are noise (otherwise
        # excessiveActuation's > 4 m/s² check catches them and locks out the whole drive)
        self.a_limit = a_limit
        self.m = GameMotion()
        self._v_prev: float | None = None
        self._t_prev: float | None = None  # time of _v_prev (frames where flow failed do not count)

    def reset(self) -> None:
        self.speed.reset()
        self.m = GameMotion()
        self._v_prev = self._t_prev = None

    def update(self, t: float, v_raw: float | None, yaw_raw: float | None,
               a_bounds: tuple[float, float] | None = None) -> GameMotion:
        m = self.m
        dt = min(0.5, max(1e-3, t - m.t)) if m.t else 0.05
        if v_raw is not None and math.isfinite(v_raw):
            v = self.speed.update(v_raw, t, a_bounds)
            if self._v_prev is not None and self._t_prev is not None:
                # use the time since the last "valid" speed: when a few frames of flow fail
                # in between, a single-frame dt would inflate acceleration several times
                dtv = min(0.5, max(1e-3, t - self._t_prev))
                a_inst = (v - self._v_prev) / dtv
                k = dtv / (self.tau_a + dtv)
                m.a += k * (a_inst - m.a)
                m.a = max(-self.a_limit, min(self.a_limit, m.a))
            self._v_prev, self._t_prev = v, t
            m.v = v
            m.valid = True
        if yaw_raw is not None and math.isfinite(yaw_raw):
            k = dt / (self.tau_yaw + dt)
            m.yaw_rate += k * (float(yaw_raw) - m.yaw_rate)
        m.heading += m.yaw_rate * dt
        m.x += m.v * math.cos(m.heading) * dt
        m.y += m.v * math.sin(m.heading) * dt
        m.t = t
        return m

    def stale(self, now: float) -> bool:
        return (not self.m.valid) or (now - self.m.t) > self.stale_s


def lane_heading_deg(xs_list: list, ys_list: list, probs: list, edge_xs: list, edge_ys: list, edge_stds: list,
                     x0: float, span: float = 25.0, min_prob: float = 0.15, max_edge_std: float = 1.0) -> tuple[float | None, str]:
    """Lane direction ahead as seen by the openpilot model (degrees,
    right positive), slope from x0 to x0+span; returns (angle, basis).

    Prefers the ego lane's two lines (laneLines[1], [2], probability
    > min_prob), else road edges (roadEdges, std < max_edge_std).
    Neither → (None, "none"): the model sees no lane to follow (e.g. car perpendicular to the road, parking lot).
    """
    def slope(xs, ys):
        if len(xs) < 2:
            return None
        y0 = float(np.interp(x0, xs, ys))
        y1 = float(np.interp(x0 + span, xs, ys))
        return math.degrees(math.atan2(y1 - y0, span))

    hs = [slope(xs_list[i], ys_list[i]) for i in (1, 2) if i < len(probs) and probs[i] > min_prob]
    hs = [h for h in hs if h is not None]
    if hs:
        return float(np.median(hs)), "lane"
    hs = [slope(edge_xs[i], edge_ys[i]) for i in range(len(edge_xs)) if i < len(edge_stds) and edge_stds[i] < max_edge_std]
    hs = [h for h in hs if h is not None]
    if hs:
        return float(np.median(hs)), "edge"
    return None, "none"
