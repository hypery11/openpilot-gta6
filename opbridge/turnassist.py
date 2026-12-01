#!/usr/bin/env python3
"""Navigation turns: game GPS turn instruction → slow down on approach → minimap confirms the corner is right ahead → the
bridge follows the route line through the turn → hand back to openpilot.

openpilot does not turn at intersections by itself. We tried "signal
to give openpilot a turn intent (FrogPilot's turn desires)":
- The model turns as soon as it gets the intent, without knowing where the intersection is. Measured at night 2026-11-20: it
  turned left when GTA showed 21 m, crossed the double yellow, drove onto the sidewalk and hit a wall.
- At other intersections it barely turned (curvature +0.005).
So turning at intersections is the "driver's" job (in a real car the driver turns too, with openpilot disengaged): the
bridge follows the minimap route line through the intersection and hands back once lanes are visible.

  idle → (instruction ≤ approach_m) approach: openpilot keeps the lane as usual, cruise lowered to turn_kph
       → (GPS distance ≤ start_m and a corner toward the instructed side is visible on the minimap route line) manual:
         openpilot disengaged, route following through the turn
       → (heading turned ≥ manual_done_turned, route ahead aligned) openpilot sees lanes → cooldown; otherwise → exit
         (keep route following)
Instruction gone too long, or not engaged → idle.

When to start turning comes from GTA's distance number (OCR): the minimap auto-zooms while navigating (approaching an
intersection the corner barely moves on screen; 2026-11-20 recording: from GPS 42 → 26 m the corner stayed about 100 px
above the arrow), so long distances derived from the minimap are inaccurate; the two agree only at GPS ≤ 12 m.
The minimap only confirms "there really is a corner in that direction": an occasional OCR misread (124 read as 1) does not
trigger an early turn.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


# Low-speed (route following, 1.5–6 m/s) stick → steering effect ratio (κ / k_full). Measured 2026-11-20 (4 runs, stick →
# body curvature 0.7 s later): body yaw rate = camodo (virtual camera already turned to the car heading by the minimap
# arrow) − rate of change of the uncompensated arrow angle (arrow − vyaw).
# Stick 0.17 → κ 0.025, 0.32 → 0.045, 0.5 → 0.076, 0.7 → 0.107, 0.9 → 0.121, nearly linear (the stick keeps changing
# while route following, so transients pull these values down; samples from steady stretches only were too few and too
# scattered) → scaled by 1.15, full lock 0.14 (turning radius about 7 m).
# Do not use the lane-keeping steer_curve (measured at > 8 m/s, weak in the middle range): the old route follower
# inverted it, and actual steering in the middle range was 1.3–1.5× what was wanted → with 0.7 s delay it swung lock to
# lock every 2.7 s and crossed the double yellow (2026-11-20, the wrong-way episode on the bridge).
LOW_SPEED_CURVE: tuple = ((0.0, 0.0), (0.2, 0.25), (0.4, 0.49), (0.6, 0.75), (0.75, 0.93), (1.0, 1.0))


def curve_effect(pts, u: float) -> float:
    """Stick value (signed) → steering effect ratio (linear interpolation)."""
    a = np.array([p[0] for p in pts], float)
    b = np.maximum.accumulate(np.array([p[1] for p in pts], float))
    return math.copysign(float(np.interp(abs(u), a, b)), u)


def curve_inverse(pts, effect: float) -> float:
    """Steering effect ratio → stick value (signed); the deadzone (the zero-effect range) is skipped."""
    a = np.array([p[0] for p in pts], float)
    b = np.maximum.accumulate(np.array([p[1] for p in pts], float))
    mag = min(abs(effect), float(b[-1]))
    if mag < 1e-6:
        return 0.0
    i0 = int(np.nonzero(b <= 1e-9)[0][-1])
    return math.copysign(float(np.interp(mag, b[i0:], a[i0:])), effect)


def pursuit(route_xy, lookahead_m: float) -> tuple[float, float, float] | None:
    """Pure pursuit: route points in the ego frame (x forward, y left, meters) → (curvature 1/m left positive, target
    bearing in degrees right positive, target distance). Target = the first route point ≥ lookahead_m from the ego car;
    route too short → last point; no route → None."""
    if route_xy is None or len(route_xy) < 2:
        return None
    pts = np.asarray(route_xy, float)
    d = np.hypot(pts[:, 0], pts[:, 1])
    idx = np.nonzero(d >= lookahead_m)[0]
    x, y = pts[idx[0]] if len(idx) else pts[-1]
    dd = float(math.hypot(x, y))
    if dd < 1.0:
        return None
    brg = math.degrees(math.atan2(-y, x))
    if x <= 0.0:
        # Target beside or behind the car (needs a U-turn): 2y/d² is then near 0 → drives straight ahead, farther and
        # farther away (2026-11-21 run 40: stopped wrong-way on a divided highway with the route directly behind).
        # Instead steer full lock toward the target's side (directly behind → turn
        # around to the left: the U-turn direction in right-hand-traffic countries)
        return math.copysign(1.0, y if abs(y) > 0.5 else 1.0), brg, dd
    return 2.0 * y / (dd * dd), brg, dd


def route_is_behind(route_xy, d_m: float = 10.0, min_deg: float = 110.0) -> bool:
    """Route line in the ego frame: the point about d_m meters along it is behind the car (bearing beyond min_deg) → U-turn
    needed. Looks at 10 m rather than the first point: the route
    starts right beside the car's front, where bearing is noisy."""
    if route_xy is None or len(route_xy) < 3:
        return False
    p = np.asarray(route_xy, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 0.6 * d_m:
        return False
    x = float(np.interp(min(d_m, s[-1]), s, p[:, 0]))
    y = float(np.interp(min(d_m, s[-1]), s, p[:, 1]))
    return abs(math.degrees(math.atan2(y, x))) > min_deg


def route_side(route_xy, d_m: float = 10.0) -> float | None:
    """Lateral position (m, left positive) of the route line about d_m meters along it: which side the route goes. Route too
    short → None."""
    if route_xy is None or len(route_xy) < 2:
        return None
    p = np.asarray(route_xy, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 2.0:
        return None
    return float(np.interp(min(d_m, s[-1]), s, p[:, 1]))


def predict_path(route_xy, v: float, yaw_rate: float, tau: float):
    """Route in the ego frame (x forward, y left) → predicted car-frame coordinates after tau seconds (speed v, yaw rate
    yaw_rate left positive, constant-turn arc). Points behind the predicted position are dropped; fewer than 2 left → return
    the original route (prediction must not break route following)."""
    if route_xy is None or len(route_xy) < 2:
        return route_xy
    p = np.asarray(route_xy, float)
    dpsi = yaw_rate * tau
    if abs(yaw_rate) < 1e-4:
        dx, dy = v * tau, 0.0
    else:
        r = v / yaw_rate
        dx, dy = r * math.sin(dpsi), r * (1.0 - math.cos(dpsi))
    c, s_ = math.cos(dpsi), math.sin(dpsi)
    q = p - [dx, dy]
    q = np.stack([q[:, 0] * c + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c], axis=1)
    keep = q[:, 0] > 0.0
    if keep.sum() < 2:
        return route_xy
    return np.vstack([[[0.0, 0.0]], q[keep]])


def predict_path_cmds(route_xy, v: float, kappas, dt: float):
    """Smith predictor: route in the ego frame (x forward, y left) → predicted car-frame coordinates after driving along
    kappas (one curvature per dt seconds, 1/m, left positive). kappas
    = commands already sent that only take effect within this delay.
    Points behind the predicted position are dropped; fewer than 2 left → return the original route."""
    if route_xy is None or len(route_xy) < 2 or not len(kappas):
        return route_xy
    x = y = psi = 0.0
    for k in kappas:
        psi += v * float(k) * dt
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
    p = np.asarray(route_xy, float)
    c, s_ = math.cos(psi), math.sin(psi)
    q = p - [x, y]
    q = np.stack([q[:, 0] * c + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c], axis=1)
    keep = q[:, 0] > 0.0
    if keep.sum() < 2:
        return route_xy
    return np.vstack([[[0.0, 0.0]], q[keep]])


def corner_ahead(route_xy, side: str | None, min_deg: float = 35.0) -> float | None:
    """On the route line in the car-heading frame, how far from the ego car (arc length along the line, m) it has turned by
    min_deg toward side ("left"/"right") relative to the heading. The visible route never turns that much → None."""
    if route_xy is None or side not in ("left", "right") or len(route_xy) < 3:
        return None
    p = np.asarray(route_xy, float)
    seg = np.diff(p, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    ang = np.degrees(np.arctan2(seg[:, 1], seg[:, 0])) * (1.0 if side == "left" else -1.0)
    for i in range(len(seg)):
        if s[i] >= 2.0 and ang[i] >= min_deg:  # the first 2 m is the straight "arrow → line start" filler
            return float(s[i])
    return None


def lane_line_offset(route_xy) -> float | None:
    """Lateral position (m, left positive) of the route line beside the ego car: fit a line to route points at x = 3–9 m
    in the car-heading frame and take the intercept at x = 0. Route not straight there (already in the corner) → None.
    The first 2–3 m is the straight "arrow → line start" filler and is not used."""
    if route_xy is None or len(route_xy) < 3:
        return None
    p = np.asarray(route_xy, float)
    sel = (p[:, 0] >= 3.0) & (p[:, 0] <= 9.0) & (np.abs(p[:, 1]) <= 5.0)
    if int(sel.sum()) < 3:
        return None
    x, y = p[sel, 0], p[sel, 1]
    b, a = np.polyfit(x, y, 1)
    if abs(math.degrees(math.atan(b))) > 12.0:
        return None
    return float(a)


def offset_path(route_xy, off_m: float) -> np.ndarray | None:
    """Route line → a parallel path offset off_m to the left (negative = right): keeps the car's original lane position.
    GTA draws the route line near the middle of the road, not on a lane; tracking the line directly pulls the car to the
    middle of the road (cuts the inside on right turns, drives into the oncoming lane on left turns).
    When the offset on the inside of a corner exceeds the turn radius, the parallel line folds back → points going backward
    are removed."""
    if route_xy is None or len(route_xy) < 2:
        return None
    p = np.asarray(route_xy, float)
    if abs(off_m) < 1e-3:
        return p
        # The start is the straight "arrow → line start" filler (sideways when the car is off the line): its normals are
        # skewed, so drop the first 2.5 m (pure pursuit looks ahead ≥ 5 m and does not need it)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] >= 6.0:
        p = p[s >= 2.5]
    t = np.gradient(p, axis=0)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    q = p + off_m * np.stack([-t[:, 1], t[:, 0]], axis=1)
    keep = [0]
    for i in range(1, len(q)):
        if float(np.dot(q[i] - q[keep[-1]], t[i])) > 0.05:
            keep.append(i)
    return q[keep] if len(keep) >= 2 else None


def turn_needed(path, d_m: float = 10.0) -> float:
    """How many more degrees the heading must turn (absolute): tangent direction (relative to the heading) of the path
    about d_m from the ego car. heading_change_ahead cannot see the second half of a corner (the remaining bend is
    within 2–3 m of the car's front); this can."""
    if path is None or len(path) < 2:
        return 0.0
    p = np.asarray(path, float)
    d = np.hypot(p[:, 0], p[:, 1])
    i = int(np.clip(np.searchsorted(np.maximum.accumulate(d), d_m), 1, len(p) - 1))
    v = p[i] - p[i - 1]
    return abs(math.degrees(math.atan2(v[1], v[0])))


def heading_change_ahead(path, s0: float = 2.0, s1: float = 12.0) -> float:
    """How many degrees (absolute) the path turns between arc lengths s0 → s1: is there a corner ahead."""
    if path is None or len(path) < 3:
        return 0.0
    p = np.asarray(path, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < s0 + 2.0:
        return 0.0

    def tangent(q: float) -> float:
        i = int(np.clip(np.searchsorted(s, q), 1, len(p) - 1))
        d = p[i] - p[i - 1]
        return math.atan2(d[1], d[0])

    a = tangent(s0) - tangent(min(s1, s[-1]))
    return abs(math.degrees((a + math.pi) % (2 * math.pi) - math.pi))


@dataclass
class FollowConfig:
    """The bridge follows the route line itself (turns at intersections, after a turn until lanes are visible, when
    stopped at an intersection with no visible lanes)."""
    look_base_m: float = 4.0  # pure pursuit lookahead = clamp(base + per·v, min, max)
    look_per_mps: float = 1.2
    look_min_m: float = 5.0
    look_max_m: float = 9.0
    # Corner ahead: shorter lookahead (pure pursuit cuts the inside of a corner by about R − √(R² − (L/2)²); R 6 m, L
    # 8 m cuts 1.5 m = onto the sidewalk)
    look_corner_base_m: float = 2.5
    look_corner_per_mps: float = 0.8
    look_corner_min_m: float = 3.5
    look_corner_max_m: float = 5.5
    # Low-speed full-lock curvature (1/m): measured 2026-11-20 with stick 0.8–1.0 at 1.5–6 m/s → median 0.08–0.12, p75 0.17
    # (see LOW_SPEED_CURVE)
    k_full: float = 0.14
    # stick → effect ratio (measured at low speed; do not use the high-speed lane-keeping curve)
    stick_curve: tuple = LOW_SPEED_CURVE
    stick_max: float = 0.95  # the normal driving limit of 0.6 (radius about 16 m) cannot make city intersection turns
    slew_per_s: float = 2.5
    tau_s: float = 0.15  # curvature low-pass (the route updates at 10 Hz in steps)
    turn_kph: float = 9.0  # corner ahead
    cruise_kph: float = 13.0
    corner_deg: float = 30.0  # path 2–12 m ahead turns more than this → corner mode (short lookahead, turn_kph)
    # Leave corner mode only below this angle (hysteresis: keep the short lookahead even when only 20° of the bend remains)
    corner_off_deg: float = 10.0
    max_lat_accel: float = 2.0
    hold_s: float = 1.0  # route lost: keep the last target this long, then brake to a stop and wait for the route
    # Delay compensation: from stick to the car actually turning takes about 0.6–0.9 s (2026-11-20 logs:
    # cross-correlation of stick → actual curvature peaks at 0.6–0.9 s). Pure pursuit looks only 4–5 m ahead, and at
    # 2.5 m/s the car moves 1.5–2 m within the delay → swings lock
    # to lock every 3–4 s (simulation: 2.1 m off with 0.8 s delay).
    # So first extrapolate the car position predict_s ahead from the
    # current speed and yaw rate, then run pure pursuit from there
    predict_s: float = 0.7
    # Smith predictor: the predicted position integrates "the commands sent from predict_s seconds ago until now" (they
    # only take effect within the delay) instead of assuming the current yaw rate stays constant. 2026-11-21 semi truck
    # (delay about 1.2 s, slow steering) with the old method: swung lock to lock about every 6 s
    smith: bool = True
    # Actual full-lock curvature = plant_gain × k_full (updated by
    # online identification, opbridge/steerid.py; semi truck about 0.5)
    plant_gain: float = 1.0


class RouteFollower:
    """Path (car-heading frame) → (steering +right, throttle, brake). inverse_curve: steering effect ratio → stick value
    (GTA's stick response is very nonlinear)."""

    def __init__(self, cfg: FollowConfig | None = None, inverse_curve=None) -> None:
        """inverse_curve: effect ratio → stick value; None = use cfg.stick_curve (measured at low speed)."""
        self.cfg = cfg or FollowConfig()
        self.inv = inverse_curve or (lambda e: curve_inverse(self.cfg.stick_curve, e))
        self.reset()

    def reset(self) -> None:
        self.kappa = 0.0
        self.u = 0.0
        self.corner = False
        # (time, curvature 1/m right positive this stick value will produce): Smith's "commands in flight"
        self.hist: deque = deque()
        self.t_prev: float | None = None
        self.last: tuple[float, tuple[float, float, float], float] | None = None  # (time, pursuit result, target speed)
        self.info: dict = {}

    def lookahead(self, v: float, corner: bool = False) -> float:
        c = self.cfg
        v = max(v, 0.0)
        if corner:
            return min(c.look_corner_max_m, max(c.look_corner_min_m, c.look_corner_base_m + c.look_corner_per_mps * v))
        return min(c.look_max_m, max(c.look_min_m, c.look_base_m + c.look_per_mps * v))

    def step(self, now: float, path, v: float, yaw_rate: float | None = None) -> tuple[float, float, float]:
        """yaw_rate: measured yaw rate (rad/s, left positive). If given → delay compensation (pursuit from the position
        predicted predict_s ahead)."""
        c = self.cfg
        dt = 0.01 if self.t_prev is None else min(0.1, max(0.0, now - self.t_prev))
        self.t_prev = now
        pp, v_t = None, None
        if path is not None and c.predict_s > 0:
            ks = self._pending(now) if c.smith else None
            if ks is not None:
                path = predict_path_cmds(path, max(0.0, v), ks, 0.05)
            elif yaw_rate is not None:
                path = predict_path(path, max(0.0, v), yaw_rate, c.predict_s)
        if path is not None:
            ahead = max(heading_change_ahead(path), turn_needed(path))
            self.corner = ahead >= (c.corner_off_deg if self.corner else c.corner_deg)
            pp = pursuit(path, self.lookahead(v, self.corner))
            if pp is not None:
                v_t = (c.turn_kph if self.corner else c.cruise_kph) / 3.6
                self.last = (now, pp, v_t)
        if pp is not None:
            pass
        elif self.last is not None and now - self.last[0] <= c.hold_s:
            _, pp, v_t = self.last
        if pp is None:  # no route: center the steering and brake to a stop (then release; L2 at standstill is reverse)
            self.kappa += (0.0 - self.kappa) * min(1.0, dt / c.tau_s)
            self.info = {"lost": True}
            return self._stick(0.0, dt), 0.0, (0.3 if v > 0.6 else 0.0)
        k_max = c.k_full * c.plant_gain  # curvature this car reaches at full lock
        k = float(np.clip(pp[0], -k_max, k_max))
        self.kappa += (k - self.kappa) * min(1.0, dt / c.tau_s)
        if abs(self.kappa) > 1e-3:
            v_t = min(v_t, math.sqrt(c.max_lat_accel / abs(self.kappa)))
        e = v_t - v
        if v < 0.4 and e > 0:
            thr, brk = 0.26, 0.0  # launch (GTA throttle < 0.2 does not move the car)
        elif e > -0.8:
            thr, brk = float(np.clip(0.14 + 0.12 * e, 0.0, 0.30)), 0.0
        else:
            thr, brk = 0.0, (float(np.clip(0.15 + 0.1 * -e, 0.0, 0.4)) if v > 0.6 else 0.0)
        self.info = {"brg": round(pp[1], 1), "look": round(pp[2], 1), "k": round(self.kappa, 4), "v_t": round(v_t * 3.6, 1)}
        return self._stick(-self.kappa, dt), thr, brk

    def _pending(self, now: float):
        """Smith predictor: curvatures that take effect over the next predict_s seconds (left positive, one per 0.05 s)
        = commands sent during [now − predict_s, now). Command history not long enough yet (route following just
        started) → None (fall back to yaw-rate extrapolation)."""
        c = self.cfg
        if not self.hist or self.hist[0][0] > now - c.predict_s + 0.1:
            return None
        ts = np.array([h[0] for h in self.hist])
        ks = np.array([h[1] for h in self.hist])
        q = np.arange(now - c.predict_s, now, 0.05)
        # the command in effect at each instant (zero-order hold)
        i = np.clip(np.searchsorted(ts, q, side="right") - 1, 0, len(ts) - 1)
        return -ks[i]  # right positive → left positive

    def effect(self, u: float) -> float:
        """Stick value → nominal curvature (1/m, right positive, without plant_gain): compared with the actual curvature
        by online identification."""
        return curve_effect(self.cfg.stick_curve, u) * self.cfg.k_full

    def _stick(self, kappa_right: float, dt: float) -> float:
        c = self.cfg
        eff = max(-1.0, min(1.0, kappa_right / (c.k_full * c.plant_gain)))
        u = math.copysign(self.inv(abs(eff)), eff)
        u = max(-c.stick_max, min(c.stick_max, u))
        du = c.slew_per_s * dt
        self.u = max(self.u - du, min(self.u + du, u))
        if self.t_prev is not None:
            self.hist.append((self.t_prev, self.effect(self.u) * c.plant_gain))
            while self.hist and self.hist[0][0] < self.t_prev - 3.0:
                self.hist.popleft()
        return self.u


@dataclass
class TurnConfig:
    approach_m: float = 70.0  # start slowing down this close
    turn_kph: float = 15.0  # cruise speed approaching the intersection
    # GPS distance ≤ this → start route following (it only starts steering 4–6 m before the corner; until then it just
    # drives straight along the line)
    start_m: float = 12.0
    # The minimap corner toward the instructed side must be within this distance (confirms it is this intersection; far away
    # the minimap is compressed)
    corner_max_m: float = 30.0
    lost_s: float = 4.0  # instruction gone this long → give up
    cooldown_s: float = 5.0  # no re-trigger this long after a turn (the instruction box is still updating)
    next_jump_m: float = 30.0  # instruction distance suddenly grows by this much → it is already the next instruction
    manual_done_dir: float = 12.0  # route-follow target bearing back within ± this many degrees…
    manual_done_turned: float = 35.0  # …and the heading has turned this much → turn done
    manual_min_s: float = 1.5
    manual_max_s: float = 14.0
    manual_max_deg: float = 110.0
    # Turn done (or stopped at an intersection with no visible lanes) but openpilot still sees no lanes: keep following
    # the route line, and hand back once aligned lanes have been visible for lane_ok_s seconds
    lane_ok_s: float = 1.0
    # Hand back after route following for this long at most (stop and wait for openpilot). At 20 s, on unmarked roads and in
    # parking lots it stopped every 20 s and took 7–15 s to resume route following (2026-11-21 run 71); during route
    # following openpilot takes over as soon as it sees aligned lanes, so a timeout is not needed to give it a chance
    exit_max_s: float = 45.0
    hold_max_s: float = 30.0  # openpilot stopped (red light): wait at most this long before starting the turn


class TurnAssist:
    def __init__(self, cfg: TurnConfig | None = None) -> None:
        self.cfg = cfg or TurnConfig()
        self.phase = ""  # "" / "approach" / "manual" / "exit" / "cooldown"
        self.t_lane: float | None = None
        self.side: str | None = None
        self.dist: float | None = None
        self.t_phase = 0.0
        self.t_seen = -1e9
        self.heading0 = 0.0
        self.turned_deg = 0.0
        self.hold_t: float | None = None  # when openpilot, stopped while approaching (red light), started waiting
        self.last_event = ""
        # (side just turned, time): do not turn again while the same instruction is still on screen
        self.done: tuple[str, float] | None = None
        # (time, predicted distance): dead-reckon with speed to reject sporadic OCR misreads
        self._pred: tuple[float, float] | None = None
        # consecutive readings that disagree with the prediction (two agreeing → the instruction really changed)
        self._odd: list[float] = []

    def _filter(self, now: float, instr, v_mps: float):
        """Distance reading → accept if it agrees with the prediction; drop a single big jump (e.g. 69 m read as 1 m); two
        consecutive readings agreeing on a jump = a new instruction."""
        if instr is None or instr.dist_m is None:
            if self._pred is not None and now - self._pred[0] > 2.0:
                self._pred, self._odd = None, []  # instruction gone for a while: the next one starts fresh
            return instr
        if self._pred is None:
            self._pred = (now, instr.dist_m)
            return instr
        t0, d0 = self._pred
        pred = max(0.0, d0 - v_mps * max(0.0, now - t0))
        if abs(instr.dist_m - pred) <= 12.0 + 0.5 * v_mps * max(0.0, now - t0):
            self._pred, self._odd = (now, instr.dist_m), []
            return instr
        self._odd.append(instr.dist_m)
        if len(self._odd) >= 2 and abs(self._odd[-1] - self._odd[-2]) <= 15.0:
            self._pred, self._odd = (now, instr.dist_m), []
            return instr
        self._pred = (now, pred)
        return type(instr)(instr.side, pred, getattr(instr, "kind", "turn"))  # use the predicted value for now

    @property
    def blinker(self) -> str | None:
        """Signal only while the bridge itself makes the turn (openpilot disengaged): openpilot turns a turn signal into
        a turn intent and the model turns too early."""
        return self.side if self.phase == "manual" else None

    @property
    def cruise_kph(self) -> float | None:
        return self.cfg.turn_kph if self.phase == "approach" else None

    @property
    def active(self) -> bool:
        return self.phase in ("approach", "manual", "exit")


    @property
    def manual(self) -> bool:
        """The bridge is driving itself (following the route line): an intersection turn (manual) or after a turn until
        lanes are visible (exit). openpilot disengaged."""
        return self.phase in ("manual", "exit")

    def start_crawl(self, now: float, why: str) -> bool:
        """Stopped at an intersection where openpilot sees no lanes (cannot take over) → follow the route line slowly
        until lanes are visible."""
        if self.phase:
            return False
        self.side, self.t_lane = None, None
        self._go("exit", now, why)
        return True

    def _go(self, phase: str, now: float, why: str) -> None:
        if phase == "cooldown" and self.side in ("left", "right"):
            self.done = (self.side, now)
        self.phase, self.t_phase = phase, now
        self.last_event = why

    def cancel(self, now: float, why: str = "cancelled") -> None:
        """End immediately (e.g. the driver turned off autopilot):
        turn signal, slowdown and the driver-style turn all stop."""
        self._go("", now, why)
        self.side = None

    def _finish(self, now: float, lane_ok: bool, why: str) -> None:
        """Turn done: openpilot sees lanes → cooldown (hand back); otherwise → keep route following until it does."""
        if lane_ok:
            self._go("cooldown", now, why)
        else:
            self.done = (self.side, now) if self.side in ("left", "right") else self.done
            self.t_lane = None
            self._go("exit", now, why + "; following the route until openpilot sees a lane")

    def update(self, now: float, instr, heading_rad: float, v_mps: float, engaged: bool,
               desire_p: float | None = None, route_dir: float | None = None, lane_ok: bool = False,
               corner_m: float | None = None, hold: bool = False) -> str:
        """instr: TurnInstr (fresh) or None; heading_rad: car heading (left positive; camera heading − minimap arrow angle);
        desire_p: (unused, parameter kept); route_dir: bearing of the route-follow target (degrees, right positive,
        car-heading frame); lane_ok: openpilot sees lanes aligned with the heading; corner_m: how far from the ego car
        (along the line, m) the "corner toward the instructed side" is on the minimap route line.
        Returns the current phase."""
        c = self.cfg
        instr = self._filter(now, instr, v_mps)
        # cooldown: regardless of whether openpilot is engaged (it is disengaged anyway when the driver takes the turn)
        if self.phase == "cooldown":
            if now - self.t_phase >= c.cooldown_s:
                self._go("", now, "")
            return self.phase
        if self.phase == "exit":  # the bridge follows the route, waiting for openpilot to see lanes
            if lane_ok:
                self.t_lane = self.t_lane if self.t_lane is not None else now
                if now - self.t_lane >= c.lane_ok_s:
                    self._go("cooldown", now, "lane found: openpilot takes over")
            else:
                self.t_lane = None
            if self.phase == "exit" and now - self.t_phase > c.exit_max_s:
                self._go("cooldown", now, f"no lane after {c.exit_max_s:.0f} s of route following")
            return self.phase
        if self.phase == "manual":  # driver takes over: openpilot is disengaged, so engaged is ignored
            sign = 1.0 if self.side == "left" else -1.0
            self.turned_deg = math.degrees(sign * (heading_rad - self.heading0))
            el = now - self.t_phase
            if route_dir is not None and abs(route_dir) <= c.manual_done_dir and el >= c.manual_min_s and \
                    self.turned_deg >= c.manual_done_turned:
                self._finish(now, lane_ok, f"driver turn done (route ahead {route_dir:+.0f} deg, yaw {self.turned_deg:.0f} deg)")
            elif self.turned_deg >= c.manual_max_deg:
                self._finish(now, lane_ok, f"driver turn done (yaw {self.turned_deg:.0f} deg)")
            elif el > c.manual_max_s:
                self._finish(now, lane_ok, f"driver turn timeout ({c.manual_max_s:.0f} s)")
            return self.phase
        if not engaged:
            if self.phase:
                self._go("", now, "disengaged")
            self.side = None
            return self.phase
        turnable = (instr is not None and instr.side in ("left", "right") and instr.dist_m is not None
                    and getattr(instr, "kind", "turn") == "turn")  # keep left/right is not an intersection turn
        if turnable and self.done is not None:
            side0, t0 = self.done
            if instr.side == side0 and instr.dist_m <= 25.0 and now - t0 < 20.0:
                # the instruction just completed (GTA keeps showing "0 m" for several seconds after the turn)
                turnable = False
            elif instr.dist_m > 30.0 or instr.side != side0 or now - t0 >= 20.0:
                self.done = None
        if turnable:
            self.t_seen = now
        if self.phase == "cooldown":
            if now - self.t_phase >= c.cooldown_s:
                self._go("", now, "")
            return self.phase
        if self.phase == "":
            if turnable and instr.dist_m <= c.approach_m:
                self.side, self.dist = instr.side, instr.dist_m
                self.hold_t = None
                self._go("approach", now, f"turn {instr.side} in {instr.dist_m:.0f} m: slowing to {c.turn_kph:.0f} km/h")
            return self.phase
        if self.phase == "approach":
            if now - self.t_seen > c.lost_s:
                self._go("", now, "instruction lost")
                return self.phase
            if turnable:
                if instr.dist_m > self.dist + c.next_jump_m:  # instruction changed (e.g. route recalculated) → start over
                    self._go("", now, "instruction changed")
                    return self.phase
                self.side, self.dist = instr.side, instr.dist_m
            if self.dist is not None and self.dist <= c.start_m and corner_m is not None and corner_m <= c.corner_max_m:
                # openpilot is stopping (red light, stop line, lead car): do not take the turn yet, since route
                # following ignores traffic lights (2026-11-20, early-morning left turn on red). Turn once it wants to
                # go; wait at most hold_max_s (do not get stuck when the model
                # stops at an intersection without signals and never moves)
                if hold and (self.hold_t is None or now - self.hold_t < c.hold_max_s):
                    if self.hold_t is None:
                        self.hold_t = now
                        self.last_event = f"turn {self.side}: waiting, openpilot is stopping (red light / stop line / traffic)"
                    return self.phase
                self.hold_t = None
                self.heading0, self.turned_deg = heading_rad, 0.0
                self._go("manual", now, f"turn {self.side}: corner {corner_m:.0f} m ahead on the minimap "
                                        f"(GPS {self.dist:.0f} m) -> following the route through it")
            return self.phase
        return self.phase


@dataclass
class KeepConfig:
    trigger_m: float = 300.0  # within this distance of "keep left/right", start moving to the outermost lane on that side
    give_up_m: float = 25.0  # too close: do not change lanes (no time)
    min_kph: float = 35.0  # openpilot lane change minimum is 32 km/h
    outer_gap_m: float = 1.8  # lane line to road edge on this side < this → already in the outermost lane
    nudge_s: float = 0.5  # how long to nudge the steering wheel after signaling
    torque: int = 1600  # simulated driver torque (Civic threshold 1200; positive = left)
    max_changes: int = 3
    settle_s: float = 3.0  # wait this long after one lane change before deciding on another


class KeepAssist:
    """Navigation "keep left/right" (highway exits, forks) → use openpilot's own lane change (turn signal + steering
    nudge) to move to that side.

    openpilot lane change: speed ≥ 32 km/h and turn signal → preLaneChange → driver applies torque that way →
    laneChangeStarting → the model changes lanes. Here we simulate the driver's turn signal and torque; once done
    (laneChangeState back to off/pre) and not yet in the outermost lane, change again."""

    def __init__(self, cfg: KeepConfig | None = None) -> None:
        self.cfg = cfg or KeepConfig()
        self.side: str | None = None
        # "" / "signal" (turn signal + nudge) / "changing" / "settle" /
        # "hold" (already outermost, wait for the instruction to end)
        self.phase = ""
        self.t_phase = 0.0
        self.changes = 0
        self.last_event = ""

    @property
    def blinker(self) -> str | None:
        return self.side if self.phase in ("signal", "changing") else None

    def torque(self, now: float) -> int:
        if self.phase == "signal" and now - self.t_phase < self.cfg.nudge_s:
            return self.cfg.torque if self.side == "left" else -self.cfg.torque
        return 0

    def _go(self, phase: str, now: float, why: str = "") -> None:
        self.phase, self.t_phase = phase, now
        if why:
            self.last_event = why

    def update(self, now: float, instr, v_mps: float, engaged: bool, outer_gap: float | None,
               lc_state: int, left_yellow: bool = False) -> str:
        """outer_gap: "lane line to road edge" distance on the instructed side (m, None = not visible); lc_state:
        modelV2.meta.laneChangeState; left_yellow: the line immediately to the left is yellow (center line of a two-way
        road) → the left is the oncoming lane, no lane change to the
        left (2026-11-20: crossed the double yellow on a two-lane road)."""
        c = self.cfg
        keep = (instr is not None and getattr(instr, "kind", "") == "keep" and instr.side in ("left", "right")
                and instr.dist_m is not None)
        if not engaged or not keep or instr.dist_m > c.trigger_m:
            if self.phase:
                self._go("", now, "keep done" if self.phase == "hold" else "keep cancelled")
            self.side, self.changes = None, 0
            return self.phase
        if self.side != instr.side:
            self.side, self.changes = instr.side, 0
            self._go("", now)
        outermost = outer_gap is not None and outer_gap < c.outer_gap_m
        if self.side == "left" and left_yellow and self.phase in ("", "signal"):
            if self.phase == "signal" or self.last_event != "keep left: the line on the left is yellow (oncoming lane)":
                self._go("hold", now, "keep left: the line on the left is yellow (oncoming lane)")
            return self.phase
        if self.phase == "":
            if outermost:
                self._go("hold", now, f"keep {self.side}: already in the outer lane")
            elif instr.dist_m < c.give_up_m or v_mps * 3.6 < c.min_kph or self.changes >= c.max_changes:
                pass
            else:
                self._go("signal", now, f"keep {self.side} in {instr.dist_m:.0f} m: lane change {self.changes + 1}")
        elif self.phase == "signal":
            if lc_state >= 2:  # laneChangeStarting / Finishing
                self._go("changing", now)
            # openpilot has not started the change (too slow, car alongside…) → cancel the signal, retry later
            elif now - self.t_phase > 3.0:
                self._go("settle", now, f"keep {self.side}: lane change did not start")
        elif self.phase == "changing":
            if lc_state < 2 or now - self.t_phase > 10.0:
                self.changes += 1
                self._go("settle", now, f"keep {self.side}: lane change {self.changes} done")
        elif self.phase == "settle":
            if now - self.t_phase >= c.settle_s:
                self._go("hold" if outermost else "", now)
        elif self.phase == "hold" and not outermost and self.changes < c.max_changes:
            self._go("", now)
        return self.phase
