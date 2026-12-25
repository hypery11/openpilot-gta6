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
        m/s, co_rel·median) of the median of its own last co_n frames.

        fill (default since 2026-12-19): flow is never replaced; odometry only fills frames without flow, scaled by its
        ratio to the flow over the last second. Measured against the route distance (6 live recordings, 75 windows of 8 s):
        mean error legacy 2.47, strict 1.28, flow only 1.11 m/s. On a sunny highway the odometry read ~5x the true
        speed for 90 s; legacy took it, openpilot believed it was at 60 km/h and the car crawled at ~12 km/h."""
        self.ratios: deque = deque(maxlen=n)
        self.abs_tol, self.rel_tol, self.min_v = abs_tol, rel_tol, min_v
        self.mode, self.max_std, self.co_rel = mode, max_std, co_rel
        self.co_recent: deque = deque(maxlen=co_n)
        self.replaced = 0
        self.rejected = 0  # strict: times odometry was unsteady and not used
        self.pairs: deque = deque(maxlen=20)  # fill: the last (flow, odometry) pairs, about 1 s
        self.filled = 0  # fill: frames without flow whose speed came from the odometry
        self.seen: deque = deque(maxlen=20)  # fill: did the last frames (about 1 s) have a flow value?
        self.held = 0  # fill: frames whose speed was carried on because the flow was mostly missing
        # fill: the bridge follows the route (turns). Frames without flow then take the odometry as it is: the flow goes away just after
        # moving off, and its last values say "standing". Whole chain replayed on 47 turns against the minimap distance: a third or more
        # of the metres not counted 32 -> 17 % of the turns (small car 41 -> 12 %), too many counted 11 -> 9 % (2026-12-20)
        self.turning = False
        self.thr_eff = 0.0
        self.doubted = 0  # fill: flow values taken as missing (near 0 under throttle)
        self.negs = 0  # fill: negative flow values under throttle (missing, or the odometry at a low estimate)

    def doubt(self, v_flow: float | None, v_now: float | None, thr: float, brk: float, driving: bool,
              ratio: float = 0.5, v_min: float = 3.0, v_co: float | None = None, v_co_std: float | None = None,
              v_neg: float = -1.0) -> float | None:
        """fill: a flow value far below the estimate while openpilot is on the throttle counts as missing (then carry_on or the
        odometry fill take over). The car cannot lose most of its speed under throttle without braking, except in a crash.

        2026-12-21, D107 at night: the flow read about 0 in half the frames for 6 s at a true ~60 km/h; every value was taken, so
        the estimate sank at the throttle limit of -2 m/s² to 1 m/s, openpilot pushed throttle 0.5 and steered for walking pace,
        and the car left the road. Threshold then 0.25 like FlowDoubt. Replayed on 112 drives against the route distance
        (scratch/op10/speed_doubt.py): dips (true > 8 m/s read below half) 63 -> 32, > 25 % too low 11.6 -> 9.9 %, mean error
        1.95 -> 1.89 m/s; slow or standing read as > 4 m/s 159 -> 166 of 1901 windows (one car stopped under throttle,
        12-19 09:07, read ~10 m/s for 3 s: too high only makes openpilot ease off and AEB brake earlier). Requiring the
        odometry to say "moving" as well changed nothing.

        2026-12-24, D299 at dawn, downhill: flows of 4.5-7.9 m/s (0.26-0.49 of the estimate) were taken at a true 77-90 km/h, the
        estimate sank from 64 to 44 km/h under throttle 0.35-0.5 and openpilot drove 90 at set 60 until the route guard caught it.
        Threshold 0.25 -> 0.5, replayed on 282 drives (scratch/op10/speed_doubt_ratio.py, 18,691 moving windows): dips 65 -> 54
        (none new), > 25 % too low 9.0 -> 8.4 %, > 20 % too high 8.1 -> 8.4 %, mean error 1.75 -> 1.74 m/s, slow or standing
        read as > 4 m/s 219 -> 222 of 3424; D299 mean error 3.82 -> 2.68 m/s. 0.6 lowers "too low" a little more but adds more
        "too high" and false moving at a standstill.

        2026-12-25, D349 at dawn, standing start: a tanker and cars passing on the left made the flow read -8..-13 m/s for 1.5 s
        while the car went 8-11 m/s (route distance) and the odometry read 5-11 m/s. Above v_min such values were already taken
        as missing (below half the estimate), but the estimate was still under 3 m/s, SpeedFilter clamped them to 0, openpilot
        steered for walking pace and the car swerved onto the right edge line. A flow below `v_neg` under throttle is now
        missing at any estimate; while the estimate is <= v_min it is replaced by the odometry (`v_co`, when fresh and steady),
        because the odometry fill's flow/odometry pairs still say "standing" there. Replayed on 333 drives
        (scratch/op10/speed_negflow.py, variant prod): starts read below 0.4x the truth 267 -> 242 windows, dips 645 -> 618, 6 better,
        0 worse, standing read as moving unchanged (515)."""
        if (self.mode == "fill" and driving and v_flow is not None and v_flow < v_neg and thr > 0.05 and brk <= 0.05):
            self.negs += 1
            if ((v_now is None or v_now <= v_min) and v_co is not None and math.isfinite(v_co)
                    and (v_co_std is None or v_co_std < 1.5)):
                return max(0.0, float(v_co))
            return None
        if (self.mode == "fill" and driving and v_flow is not None and v_now is not None and v_now > v_min
                and thr > 0.05 and brk <= 0.05 and v_flow < ratio * v_now):
            self.doubted += 1
            return None
        return v_flow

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

    def _fill(self, v_flow: float | None, v_co: float) -> float | None:
        self.co_recent.append(v_co)
        if v_flow is not None:
            self.pairs.append((v_flow, v_co))
            if v_flow > self.min_v and v_co > self.min_v * 0.5:
                self.ratios.append(v_co / v_flow)  # for the log only
            return v_flow
        if self.turning:
            self.filled += 1
            return float(np.median(self.co_recent))
        if len(self.pairs) < 5:
            return None
        f0, c0 = (max(0.0, float(q)) for q in np.median(np.asarray(self.pairs), axis=0))
        self.filled += 1
        if f0 < 0.3 or c0 < 0.5:  # (nearly) standing still: no usable ratio
            return f0
        return min(f0 * v_co / c0, 2.0 * f0 + 1.0)

    def carry_on(self, v_flow: float | None, v_now: float | None, thr: float, brk: float, dt: float, cover: float = 0.3) -> float | None:
        """fill: the speed to use while the flow is mostly missing (under `cover` of the last second), None otherwise.

        The few flow values left then are far too low (2026-12-20, D54: 5-11 m/s at a true 20), and scaling the odometry by them
        pulled the estimate from 59 to 41 km/h under throttle. So the estimate goes on with what our pedals do to it.
        Replayed on 64 drives, 1597 windows with little flow: mean error 2.43 -> 2.24 m/s, > 20 % too high 6.1 -> 4.1 %,
        > 25 % too low 19.2 -> 18.0 %, no change at standstill. Using the odometry instead was no better.
        Throttle counts too since D57: in D56 the estimate stayed at 54 km/h under throttle 0.5 while the car went from 69 to 75.
        Same model as SpeedPredictor with a stronger engine (4.0 instead of 3.0): small car > 25 % too low 19.4 -> 15.8 %, mean
        error 2.30 -> 2.14 m/s, other cars 19.8 -> 15.9 %. Pulling it to the route speed as well added nothing.
        v_now: the filtered speed. Times 3 because the median of 5 in SpeedFilter lags by two frames."""
        if self.mode != "fill":
            return None
        self.seen.append(v_flow is not None)
        dt = min(0.2, max(0.0, dt))
        self.thr_eff += dt / (0.8 + dt) * (thr - self.thr_eff)  # the engine answers late
        if self.turning or v_now is None or len(self.seen) < self.seen.maxlen or float(np.mean(self.seen)) >= cover:
            return None
        self.held += 1
        a = (4.0 * self.thr_eff - 0.09 * v_now if self.thr_eff > 0.02 else -0.7) - 8.0 * brk
        return max(0.0, v_now + 3.0 * a * dt)

    def check(self, v_flow: float | None, v_co: float | None, v_co_std: float | None = None) -> float | None:
        if self.mode == "off" or v_co is None or not math.isfinite(v_co):
            return v_flow
        if self.mode == "fill":
            return self._fill(v_flow, max(0.0, v_co))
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
      throttle on −2 (drag), at least 0.3 throttle −1, coasting −3 (engine braking 1.5 plus margin),
      braking −(2.5 + 1.5·L2/0.12), at most −9.
    2026-12-25 (D317, dusk, SR-45 left curve): flows at 0.47-0.79 of the estimate under throttle 0.45-0.5 pulled the estimate
    down at exactly −2 for 4 s (16.5 → 7.7 m/s, true ~16); openpilot divides its yaw rate by this speed, asked about twice
    the curvature and the car cut onto the double yellow with an oncoming car. −1 from throttle 0.3 up, replay of 300 drives
    (scratch/op10/speed_thr_decel.py): > 25 % too low 8.5 → 7.2 %, > 20 % too high 8.1 → 8.8 %, below 0.6× true 1.55 → 1.37 %,
    above 1.5× 1.15 → 1.22 %, mean error 1.74 → 1.72 m/s, 33 drives better / 15 worse; D317 lowest estimate/true 0.53 → 0.71.
    −1 at any throttle was worse (too high 9.5 %).
    In a crash the real speed drops to zero at once and the estimate catches up
    about 1 s later: overestimating → AEB TTC errs conservative, acceptable."""
    if brk > 0.05:
        return -min(9.0, 2.5 + 1.5 * brk / 0.12), 0.3
    if thr < 0.05:
        return -3.0, 0.8
    return (-1.0 if thr >= 0.3 else -2.0), min(6.0, 1.0 + 10.0 * thr)


def pedal_decel(thr: float, brk: float) -> float:
    """Typical deceleration (m/s², <= 0) for the pedals we send: engine braking 1.5, about 2.6 at L2 0.13; 0 on the
    throttle. accel_bounds gives the limits, this the value to expect."""
    if brk > 0.05:
        return -(1.5 + 8.5 * brk)
    return -1.5 if thr < 0.05 else 0.0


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
        self._floor: float | None = None  # see apply_floor

    def reset(self) -> None:
        self.speed.reset()
        self._floor = None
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

    def apply_floor(self, floor: float | None, dt: float, up: float = 3.0, down: float = 2.0) -> float:
        """Raise the reported speed to `floor` (RouteSpeedGuard: the route shows we are at least this fast); call after
        update(). Returns the estimate without the floor. It moves by at most up/down m/s²: a jump would look like a huge
        acceleration to openpilot (excessiveActuation locks the whole drive), and dropping back at once when a few
        readings are missing would put the throttle straight back on."""
        est = self.m.v
        dt = min(0.2, max(0.0, dt))
        if floor is not None and floor > est:
            self._floor = max(est, min(floor, (est if self._floor is None else self._floor) + up * dt))
        elif self._floor is not None:
            self._floor -= down * dt
        if self._floor is not None:
            if self._floor <= est:
                self._floor = None
            else:
                self.m.v = self._floor
        return est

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
