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
    b = route_bearing_deg(route_xy, d_m)
    return b is not None and abs(b) > min_deg


def route_bearing_deg(route_xy, d_m: float = 10.0) -> float | None:
    """Bearing (deg, left positive) of the point about d_m meters along the route line; None if the line is too short to tell."""
    if route_xy is None or len(route_xy) < 3:
        return None
    p = np.asarray(route_xy, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 0.6 * d_m:
        return None
    x = float(np.interp(min(d_m, s[-1]), s, p[:, 0]))
    y = float(np.interp(min(d_m, s[-1]), s, p[:, 1]))
    return math.degrees(math.atan2(y, x))


@dataclass
class ForwardEnd:
    """Driving straight on because the route was behind us (_go_forward): the line is ahead or beside us again → follow it now,
    not after the full 12 s.

    2026-12-19, D23: the line was 70-90 deg to the right 0.6 s after the start; 12 s straight on led into a building site and
    across the path of a van. In 41 earlier stretches the line was back within 95 deg in 24, in 22 of them after 0.5-5.3 s,
    and the car went on straight, away from it."""

    max_deg: float = 95.0  # route_is_behind() starts at 110: the gap keeps the two from taking turns
    hold_s: float = 0.7
    _since: float | None = None
    _read_t: float = -1e9

    def update(self, read_t: float, route_xy) -> bool:
        """read_t: when the line was read. True = stop going straight on. An unreadable line neither counts nor starts over
        for 1.5 s (the minimap is often covered for a moment)."""
        if read_t == self._read_t:
            return False
        b = route_bearing_deg(route_xy)
        if b is None:
            return False
        gap, self._read_t = read_t - self._read_t, read_t
        if abs(b) >= self.max_deg:
            self._since = None
            return False
        if self._since is None or gap > 1.5:
            self._since = read_t
            return False
        return read_t - self._since >= self.hold_s - 0.05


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


def kept_offset(samples, now: float, k: float, turning: bool) -> float:
    """Position of the GPS line beside our lane (real metres, left positive) that route following keeps. samples: (time,
    lane_line_offset() in map metres) while openpilot kept the lane; k: real metres per map metre. Nothing usable -> 0 = along the line.
    Only the last 2.5 s: 2026-12-20 (D69) the car changed into the turn lane 3 s before the turn, the median of 8 s still said 2.6 m,
    and the car steered away from the corner all the way through it. At most 1.2 m in a turn: before 11 recorded turns the line was
    0.6-1.4 m to the right; in the simulated corner 1.2 m gets round in 94-100 %, 2.6 m in half of the runs."""
    ys = [y * k for t, y in samples if now - t < 2.5]
    if len(ys) < 5:
        return 0.0
    m = float(np.median(ys))
    if float(np.mean(np.abs(np.asarray(ys) - m) <= 0.8)) < 0.7:  # scattered, or two lines read in turn
        return 0.0
    lim = 1.2 if turning else 3.0
    return float(np.clip(m, -lim, lim))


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


def real_path(route_xy, off_m: float, k: float) -> np.ndarray | None:
    """Route line in map metres → path in real metres (k real metres per map metre), off_m to the left, one point per metre.
    offset_path drops the first 2.5 m and the map's points are 1 m apart; in map metres that is 7 m and 2.7 m (2026-12-20: the
    look-ahead before corners was 9-10 m instead of 5.4 m)."""
    if route_xy is None or len(route_xy) < 2:
        return None

    def resample(p: np.ndarray) -> np.ndarray:
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        q = np.append(np.arange(0.0, s[-1] - 0.3, 1.0), s[-1])
        return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1)

    p = offset_path(resample(np.asarray(route_xy, float) * k), off_m)
    return None if p is None else resample(p)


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


def line_comes_across(path, k: float, look_m: float, min_deg: float = 20.0, within_m: float = 12.0, over_m: float = 1.5) -> bool:
    """The curvature k (left positive) steers towards a piece of the route that lies on one side of us, but from there, look_m
    away, the route leads at least min_deg to the other side, crosses our straight-ahead axis within within_m and ends up at
    least over_m on the other side: driving straight on meets it. (Before a corner the route is still parallel to us: False.)
    The direction is taken over the 2 m after that point: the minimap does not draw the first 4-5 m, they are filled in with a
    straight line from the car, whose direction says nothing about the road."""
    if path is None or len(path) < 3 or abs(k) < 1e-6:
        return False
    p = np.asarray(path, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    y = p[:, 1] * math.copysign(1.0, k)  # positive = the side k steers to
    j = int(np.clip(np.searchsorted(np.maximum.accumulate(np.hypot(p[:, 0], p[:, 1])), look_m), 2, len(p) - 1))
    x2, y2 = (float(np.interp(s[j] + 2.0, s, q)) for q in (p[:, 0], y))
    if math.degrees(math.atan2(y[j] - y2, x2 - p[j, 0])) < min_deg:
        return False
    i = np.nonzero((y[:-1] > 0.0) & (y[1:] <= 0.0) & (s[1:] <= within_m) & (p[1:, 0] > 0.0))[0]
    return bool(len(i)) and float(y[i[0] + 1:].min()) <= -over_m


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
    # Inside the line in a corner: do not steer back out to it when it comes across in front of us anyway. The short look-ahead
    # point is then on the outer side; with 0.7 s of delay the car swung to the wrong side first, then to full lock. 2026-12-19
    # (D19): 33 deg into a left turn it steered right, stood across the junction and met a van; seen in 88 of 498 recordings
    # Only where the route itself already bends (20 deg): before the corner, steering back to the line is right (864 simulated
    # starts inside the corner: 236 swing out less by > 0.3 m, none more; 360 approaches: none worse, without this condition 60)
    no_outward: bool = True
    no_outward_deg: float = 20.0
    # still slower than crawl_mps after crawl_s at full throttle (0.3) → crawl_r2 (2026-12-19, D20: 37 s at 3.4 km/h)
    crawl_mps: float = 1.7
    crawl_s: float = 2.5
    crawl_r2: float = 0.5
    # Wants to go faster, gives throttle and does not get faster (uphill, heavy car): add throttle step by step up to boost_r2. 2026-12-19
    # (D28): 0.3 was too little on a highway ramp, the pickup stopped, counted as stuck and reversed into the car behind, whose
    # driver dragged us out. 40 of 548 recorded "stuck" recoveries began with such a slow stop
    boost_r2: float = 0.5  # what openpilot may use as well
    boost_per_s: float = 0.5
    boost_wait_s: float = 0.1  # not faster for this long
    boost_err: float = 0.4  # m/s below the wanted speed
    # Standing start: the car needs 0.8 s (median of 72 starts) before it moves, by then the throttle has been raised to boost_r2,
    # the rear wheels spin and throttle x stick turns the car, not its speed: 48 deg in 1.8 s at full lock (fit over 32 starts:
    # like 8 m/s more per unit of throttle). The Smith predictor did not know that, so the stick came back too late: round onto
    # the sidewalk, then to the other side (2026-12-20, D72). In closed loop, cars that slide: stick from one side to the other after
    # 33 % of the starts, 5 % with this (4 as good as 6 or 8); cars that do not slide: unchanged. Limiting the stick instead made
    # the car run up to 1.2 m wider. Faded out from 2 to 3 m/s; 0 = off
    start_slide_mps: float = 4.0
    # The speed we see answers our pedals speed_lead_s late. Without allowing for that the pedals swung between throttle 0.5 and brake
    # 0.25 every 2-3 s and the car between 2 and 15 km/h at a target of 9 (2026-12-20, D73; 1320 s of route following: the speed turned
    # round by 5 km/h or more every 2.7 s). Smith predictor: add what a model of the car gained during the last speed_lead_s, so that a
    # wrong model costs nothing once the speed is steady. Fitted to the optical flow of 8 drives with the small car, 400 windows of
    # 2 s: error 0.48 m/s on windows not used for the fit, 1.75 for "keeps its speed". 0 = off
    speed_lead_s: float = 0.45
    lead_engine: tuple[float, float] = (8.8, 0.4)  # m/s2 = a * throttle ^ b
    lead_brake: tuple[float, float] = (16.9, 1.5)  # m/s2 = a * brake ^ b
    lead_drag: tuple[float, float] = (2.7, 0.3)  # m/s2 = a + b * v
    corner_deg: float = 30.0  # path 2–12 m ahead turns more than this → corner mode (short lookahead, turn_kph)
    # Leave corner mode only below this angle (hysteresis: keep the short lookahead even when only 20° of the bend remains)
    corner_off_deg: float = 10.0
    # The minimap draws no route under and around the arrow; the route starts with a straight fill from the car to the first drawn point
    # (opgta6/vision/minimap.py). Fill longer than the look-ahead (the drawn line starts far from the car) → aim at the first drawn point,
    # and judge corners only on the drawn line. The fill carries nothing but that direction: pursuing a point 5 m along it asked for a
    # 4x sharper turn toward the same point. 2026-12-22, 65 exit episodes since 12-21 replayed: lost-lane / wrong-side hand-overs with
    # the drawn line starting > 8 m away were 8 of the 9 bad ones (sidewalk, plaza, car turned round), 0 bad of 12 with ≤ 8 m; D117
    # went full lock into a driveway aiming 5 m along a 24 m fill (the 25 deg fill also switched on corner mode)
    fill_aim: bool = True
    max_lat_accel: float = 2.0
    hold_s: float = 1.0  # route lost: keep the last target this long, then brake to a stop and wait for the route
    # Delay compensation: from stick to the car actually turning takes about 0.6–0.9 s (2026-11-20 logs:
    # cross-correlation of stick → actual curvature peaks at 0.6–0.9 s). Pure pursuit looks only 4–5 m ahead, and at
    # 2.5 m/s the car moves 1.5–2 m within the delay → swings lock
    # to lock every 3–4 s (simulation: 2.1 m off with 0.8 s delay).
    # So first extrapolate the car position predict_s ahead from the
    # current speed and yaw rate, then run pure pursuit from there
    # 2026-12-20: against the true heading (north mark + minimap arrow) 8 drives of the small car gave 0.55-0.6 s and gain 1.3-1.4,
    # whichever drive was left out; 1.2 is nearly as good there (6.0 deg, 0.7 s and 1.0: 6.9) and no worse in 17 older drives.
    predict_s: float = 0.6
    # Smith predictor: the predicted position integrates "the commands sent from predict_s seconds ago until now" (they
    # only take effect within the delay) instead of assuming the current yaw rate stays constant. 2026-11-21 semi truck
    # (delay about 1.2 s, slow steering) with the old method: swung lock to lock about every 6 s
    smith: bool = True
    # Actual full-lock curvature = plant_gain × k_full (updated by
    # online identification, opbridge/steerid.py; semi truck about 0.5)
    plant_gain: float = 1.2


class RouteFollower:
    """Path (car-heading frame) → (steering +right, throttle, brake). inverse_curve: steering effect ratio → stick value
    (GTA's stick response is very nonlinear)."""

    def __init__(self, cfg: FollowConfig | None = None, inverse_curve=None) -> None:
        """inverse_curve: effect ratio → stick value; None = use cfg.stick_curve (measured at low speed)."""
        self.cfg = cfg or FollowConfig()
        self.inv = inverse_curve or (lambda e: curve_inverse(self.cfg.stick_curve, e))
        # Not part of reset(): openpilot's brake is still at work when it hands over (D74: 12 to 5 km/h, then throttle 0.5)
        self.v_model: float | None = None  # speed of the model car (speed_lead_s)
        self.v_hist: deque = deque()  # (time, v_model)
        # Full-lock curvature at speed v relative to standing (None = the same at every speed). k_full and stick_curve were
        # measured at 1.5-6 m/s; at 60 km/h this car reaches only about half of it (lateral gains table, the one openpilot's
        # lane keeping steers with at gain ~1.0). Set by opbridge/run.py. 2026-12-23 D224: wrong-side hand-over at 60 km/h,
        # stick +0.4/-0.72/+0.45/-0.33/+0.44 onto the motorway shoulder; the closed loop (scratch/op10/hi_sim.py) did not
        # reproduce that swing either way, with this the overshoot at 60 km/h was 2.28 m p90 instead of 2.42; below 7.5 m/s no change
        self.lock_scale = None
        self.v_now = 0.0
        self.reset()

    def reset(self) -> None:
        self.kappa = 0.0
        self.u = 0.0
        self.corner = False
        # (time, curvature 1/m right positive this stick value will produce, throttle then): Smith's "commands in flight"
        self.hist: deque = deque()
        self.t_prev: float | None = None
        self.last: tuple[float, tuple[float, float, float], float] | None = None  # (time, pursuit result, target speed)
        self.last_path: tuple | None = None  # (time, path): carried along by our own steering while no line is seen
        self.last_fill = 0.0  # fill_m that came with last_path
        self.info: dict = {}
        self.crawl_t: float | None = None  # since when the car crawls at full throttle
        self.boost = 0.0  # throttle added because the car does not get faster
        self.boost_v: tuple[float, float] | None = None  # (since when not faster than, this speed)
        self.thr_f = 0.0  # throttle of the last 0.1 s or so
        self.pedals = (0.0, 0.0)  # what we asked for last time

    def lookahead(self, v: float, corner: bool = False) -> float:
        c = self.cfg
        v = max(v, 0.0)
        if corner:
            return min(c.look_corner_max_m, max(c.look_corner_min_m, c.look_corner_base_m + c.look_corner_per_mps * v))
        return min(c.look_max_m, max(c.look_min_m, c.look_base_m + c.look_per_mps * v))

    def step(self, now: float, path, v: float, yaw_rate: float | None = None,
             pedals: tuple[float, float] | None = None, fill_m: float = 0.0) -> tuple[float, float, float]:
        """yaw_rate: measured yaw rate (rad/s, left positive). If given → delay compensation (pursuit from the position
        predicted predict_s ahead). pedals: (throttle, brake) really sent since the last call, if not ours (AEB).
        fill_m: distance (m, same units as path) from the car to the first point the minimap really draws (FollowConfig.fill_aim)."""
        c = self.cfg
        dt = 0.01 if self.t_prev is None else min(0.1, max(0.0, now - self.t_prev))
        self.t_prev = now
        self.v_now = max(0.0, v)
        v_soon = max(0.0, v + self.watch(now, v, *(self.pedals if pedals is None else pedals)))
        self.pedals = (0.0, 0.0)
        pp, v_t = None, None
        since = now
        if path is not None:
            self.last_path = (now, path)
            self.last_fill = fill_m
        elif self.last_path is not None and c.smith and now - self.last_path[0] <= c.hold_s and self._pending(now, v, self.last_path[0]) is not None:
            # No line for a moment (the camera looks back after R3, a blurred arrow): the last one, seen from where our own steering has
            # brought us since. Keeping the old target instead goes on turning after the car points the right way
            since, path = self.last_path
            fill_m = self.last_fill
        if path is not None and c.predict_s > 0:
            ks = self._pending(now, v, since) if c.smith else None
            if ks is not None:
                path = predict_path_cmds(path, max(0.0, v), ks, 0.05)
            elif yaw_rate is not None:
                path = predict_path(path, max(0.0, v), yaw_rate, c.predict_s)
        if path is not None:
            fm = max(0.0, fill_m) if c.fill_aim else 0.0
            ahead = max(heading_change_ahead(path, max(2.0, fm + 1.0), max(12.0, fm + 10.0)), turn_needed(path, max(10.0, fm + 2.0)))
            self.corner = ahead >= (c.corner_off_deg if self.corner else c.corner_deg)
            look = self.lookahead(v, self.corner)
            pp = pursuit(path, fm + 0.5 if fm > look else look)
            if c.no_outward and self.corner and pp is not None and abs(pp[1]) < 90.0 and line_comes_across(path, pp[0], pp[2], c.no_outward_deg):
                pp = (0.0, pp[1], pp[2])
            if pp is not None:
                v_t = (c.turn_kph if self.corner else c.cruise_kph) / 3.6
                if since == now:
                    self.last = (now, pp, v_t)
        if pp is not None:
            pass
        elif self.last is not None and now - self.last[0] <= c.hold_s:
            _, pp, v_t = self.last
        if pp is None:  # no route: center the steering and brake to a stop (then release; L2 at standstill is reverse)
            self.kappa += (0.0 - self.kappa) * min(1.0, dt / c.tau_s)
            self.info = {"lost": True}
            self.pedals = (0.0, 0.3 if v > 0.6 else 0.0)
            return self._stick(0.0, dt), *self.pedals
        k_max = self._full_lock()  # curvature this car reaches at full lock at this speed
        k = float(np.clip(pp[0], -k_max, k_max))
        self.kappa += (k - self.kappa) * min(1.0, dt / c.tau_s)
        if abs(self.kappa) > 1e-3:
            v_t = min(v_t, math.sqrt(c.max_lat_accel / abs(self.kappa)))
        e = v_t - v_soon
        if v < 0.4 and e > 0:
            thr, brk = 0.26, 0.0  # launch (GTA throttle < 0.2 does not move the car)
        elif e > -0.8:
            thr, brk = float(np.clip(0.14 + 0.12 * e, 0.0, 0.30)), 0.0
        else:
            thr, brk = 0.0, (float(np.clip(0.15 + 0.1 * -e, 0.0, 0.4)) if v > 0.6 else 0.0)
        thr = self._boosted(now, dt, v, e, thr, brk)
        # Crawling at full throttle: more of it. A heavy truck gets going; a car that pushes something along does not, which is how the
        # stuck recovery tells the two apart (RecoveryConfig.drag_*). Not at a standstill: AEB or traffic may be holding the car
        crawl = thr >= 0.28 and 0.6 <= v < c.crawl_mps
        self.crawl_t = (self.crawl_t if self.crawl_t is not None else now) if crawl else None
        if self.crawl_t is not None and now - self.crawl_t > c.crawl_s:
            thr = max(thr, c.crawl_r2)
        self.info = {"brg": round(pp[1], 1), "look": round(pp[2], 1), "k": round(self.kappa, 4), "v_t": round(v_t * 3.6, 1),
                     "fill": round(fill_m, 1)}
        self.thr_f += (thr - self.thr_f) * dt / (dt + 0.1)
        self.pedals = (thr, brk)
        return self._stick(-self.kappa, dt), thr, brk

    def watch(self, now: float, v: float, thr: float, brk: float) -> float:
        """Speed change (m/s) the pedals of the last speed_lead_s will still bring (see FollowConfig.speed_lead_s). Called all the time,
        also while openpilot drives; a second call at the same time changes nothing. thr, brk: sent since the last call."""
        c = self.cfg
        if c.speed_lead_s <= 0.0:
            return 0.0
        dt = now - self.v_hist[-1][0] if self.v_hist else None
        if dt is None or abs(dt) > 0.5:  # nobody told us the pedals for a while: start again from the speed we see
            self.v_hist.clear()
            self.v_model = v
            self.v_hist.append((now, v))
            return 0.0
        if dt > 0.0:
            m = self.v_model
            a = c.lead_engine[0] * max(0.0, thr) ** c.lead_engine[1] - c.lead_drag[1] * m
            a -= (c.lead_brake[0] * max(0.0, brk) ** c.lead_brake[1] + c.lead_drag[0]) * min(1.0, m / 0.3)  # a standing car is not pushed back
            self.v_model = max(0.0, m + a * min(dt, 0.1))
            self.v_hist.append((now, self.v_model))
            while len(self.v_hist) > 1 and self.v_hist[1][0] <= now - c.speed_lead_s:
                self.v_hist.popleft()
        return self.v_model - self.v_hist[0][1]

    def _slide(self, v: float, thr):
        """How many times more than its speed says the car turns at walking pace with the throttle down (spinning rear wheels).
        v must be the speed the result is multiplied with, the present one: with the speed when the command was sent (about 0, so
        factor 6) times the present speed, 40-50 deg too much were expected after a standing start and the stick went to the other
        stop (2026-12-20, D75). 320 moments after standing starts against the north mark: error 11.5 deg, 8.4 like this, 10.3 without"""
        s = self.cfg.start_slide_mps * thr * min(1.0, max(0.0, 3.0 - v))
        return np.minimum(6.0, 1.0 + s / max(v, 0.3))

    def _boosted(self, now: float, dt: float, v: float, e: float, thr: float, brk: float) -> float:
        """Throttle plus what the slope needs. Goes away at once when braking or when something holds the car (release_boost)."""
        c = self.cfg
        if brk > 0.0:
            self.release_boost()
            return thr
        if self.boost_v is None or v > self.boost_v[1] + 0.05 or v < self.boost_v[1] - 0.5:
            # faster than before: no more needed. Much slower: compare with the present speed from now on
            self.boost_v = (now if self.boost_v is None or v > self.boost_v[1] else self.boost_v[0], v)
        if e < 0.2:
            self.boost = max(0.0, self.boost - 2.0 * c.boost_per_s * dt)
        elif e > c.boost_err and thr > 0.15 and now - self.boost_v[0] > c.boost_wait_s:
            self.boost += c.boost_per_s * dt
        elif now - self.boost_v[0] <= c.boost_wait_s:  # getting faster: a little less, the slope ends somewhere
            self.boost -= 0.5 * c.boost_per_s * dt
        self.boost = max(0.0, min(self.boost, c.boost_r2 - thr))
        return thr + self.boost

    def release_boost(self) -> None:
        """AEB, crossing traffic or the camera took the throttle away: standing still says nothing about the slope."""
        self.boost, self.boost_v = 0.0, None

    def _pending(self, now: float, v: float, since: float | None = None):
        """Smith predictor: curvatures that take effect over the next predict_s seconds (left positive, one per 0.05 s)
        = commands sent during [now − predict_s, now). Command history not long enough yet (route following just
        started) → None (fall back to yaw-rate extrapolation). since: the line was read then, not now → also what took effect in between."""
        c = self.cfg
        since = now if since is None else since
        if not self.hist or self.hist[0][0] > since - c.predict_s + 0.1:
            return None
        ts = np.array([h[0] for h in self.hist])
        ks = np.array([h[1] for h in self.hist]) * self._slide(max(0.0, v), np.array([h[2] for h in self.hist]))
        q = np.arange(since - c.predict_s, now - 1e-6, 0.05)  # 1e-6: 0.6 s are 12 steps, not 13
        # the command in effect at each instant (zero-order hold)
        i = np.clip(np.searchsorted(ts, q, side="right") - 1, 0, len(ts) - 1)
        return -ks[i]  # right positive → left positive

    def effect(self, u: float) -> float:
        """Stick value → nominal curvature (1/m, right positive, without plant_gain): compared with the actual curvature
        by online identification."""
        return curve_effect(self.cfg.stick_curve, u) * self.cfg.k_full

    def sent(self, u: float) -> None:
        """The stick really sent after step(), if another rule changed it (a car beside us: 0). Taken for sent, the turn that never came
        was missing from the prediction (2026-12-30, D405: 0.5 s at 0 while asking for 0.3, then 0.68)."""
        if self.hist:
            self.hist[-1] = (self.hist[-1][0], self.effect(u) * self._full_lock() / self.cfg.k_full, self.hist[-1][2])
            self.u = u

    def _full_lock(self) -> float:
        """Curvature (1/m) this car reaches at full lock at the present speed."""
        s = 1.0 if self.lock_scale is None else max(0.05, float(self.lock_scale(self.v_now)))
        return self.cfg.k_full * self.cfg.plant_gain * s

    def _stick(self, kappa_right: float, dt: float) -> float:
        c = self.cfg
        lock = self._full_lock()
        eff = max(-1.0, min(1.0, kappa_right / lock))
        u = math.copysign(self.inv(abs(eff)), eff)
        u = max(-c.stick_max, min(c.stick_max, u))
        du = c.slew_per_s * dt
        self.u = max(self.u - du, min(self.u + du, u))
        if self.t_prev is not None:
            self.hist.append((self.t_prev, self.effect(self.u) * lock / c.k_full, self.thr_f))
            while self.hist and self.hist[0][0] < self.t_prev - 3.0:
                self.hist.popleft()
        return self.u


@dataclass
class TurnConfig:
    approach_m: float = 70.0  # start slowing down this close, or earlier when fast: where approach_decel is enough
    # openpilot brakes for a lower cruise speed at no more than 0.5 m/s² (2026-12-19: 53 -> 51 km/h over the last 50 m; of 31
    # recorded approaches from over 45 km/h, 10 entered the corner above 30 km/h). The bridge adds the missing braking
    approach_decel: float = 1.5
    approach_decel_max: float = 3.0
    # The speed estimate lags while braking (122 recordings: median 12 km/h too high when braking harder than 1.5 m/s²), so
    # the car braked on to a standstill before the corner. The distance on screen counts down about 5 times a second:
    # its speed over countdown_s, plus a margin, caps the estimate (never below countdown_floor of it)
    countdown_s: float = 1.0
    countdown_margin: float = 1.0
    countdown_floor: float = 0.4
    # Release the brake this much (m/s) above turn_kph, because it goes on working for about half a second (45 simulated
    # approaches: 0.3 -> slowest 3.5 km/h, 1.8 -> 7.6 km/h, at the corner at most 18.7 km/h)
    hold_early: float = 1.8
    turn_kph: float = 15.0  # cruise speed approaching the intersection
    # openpilot may not speed up again beyond a speed that this gentle braking (m/s²) still brings down to turn_kph in time
    # (2026-12-19: down to 11 km/h 28 m before a left turn, then back up to 27 km/h into the corner)
    ease_decel: float = 0.7
    # GPS distance ≤ this → start route following (it only starts steering 4–6 m before the corner; until then it just
    # drives straight along the line)
    start_m: float = 12.0
    # The minimap corner toward the instructed side must be within this distance (confirms it is this intersection; far away
    # the minimap is compressed)
    corner_max_m: float = 30.0
    lost_s: float = 4.0  # instruction gone this long → give up
    cooldown_s: float = 5.0  # no re-trigger this long after a turn (the instruction box is still updating)
    # ... unless the next turn has been announced this long. For 17 of 34 turns that came within 12 s of the last one, slowing down
    # began only when the 5 s were over (2026-12-20, D77: 27 km/h 10 m before a right turn, 44 m after a left one)
    next_seen_s: float = 0.6
    next_jump_m: float = 30.0  # instruction distance suddenly grows by this much → it is already the next instruction
    manual_done_dir: float = 12.0  # route-follow target bearing back within ± this many degrees…
    manual_done_turned: float = 35.0  # …and the heading has turned this much → turn done
    manual_min_s: float = 1.5
    manual_max_s: float = 14.0  # counted while the car moves
    # Standing in the turn (held by the emergency brake, crossing traffic) does not count: 2026-12-19 (D26) the 14 s ran out
    # after 6 s at a standstill, openpilot got the car 42 deg into the turn and "reverse around it after 15 s" never came
    manual_still_v: float = 0.3  # m/s
    manual_cap_s: float = 60.0  # at most this long in all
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
        self.moved_s = 0.0  # seconds of the current phase the car was moving
        self._countdown: deque[tuple[float, float]] = deque()  # (time, distance) whenever the distance on screen changed
        self._now = 0.0
        self.hold_t: float | None = None  # when openpilot, stopped while approaching (red light), started waiting
        self.last_event = ""
        # (side just turned, time): do not turn again while the same instruction is still on screen
        self.done: tuple[str, float] | None = None
        # (time, predicted distance): dead-reckon with speed to reject sporadic OCR misreads
        self._pred: tuple[float, float] | None = None
        # consecutive readings that disagree with the prediction (two agreeing → the instruction really changed)
        self._odd: list[float] = []
        self.t_next: float | None = None  # since when the turn after this one is announced (cooldown)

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

    def _is_next_turn(self, instr) -> bool:
        """The instruction on screen is a turn, and not the one just made (GTA keeps showing that at "0 m" for seconds)."""
        if instr is None or instr.side not in ("left", "right") or instr.dist_m is None or getattr(instr, "kind", "turn") != "turn":
            return False
        # Route following without a turn (start_crawl) ends in the same pause: nothing was made, so any turn is the next one
        # (2026-12-20, D87: 18 m before a right turn, which then began 6 s late, in the junction at 27 km/h; 3 of 141 drives)
        if self.done is None or self._now - self.done[1] >= 20.0:
            return True
        return instr.side != self.done[0] or instr.dist_m > 30.0

    def _count(self, now: float) -> None:
        q = self._countdown
        if not q or q[-1][1] != self.dist:
            q.append((now, self.dist))
        while len(q) > 2 and now - q[1][0] >= self.cfg.countdown_s:
            q.popleft()

    @property
    def blinker(self) -> str | None:
        """Signal only while the bridge itself makes the turn (openpilot disengaged): openpilot turns a turn signal into
        a turn intent and the model turns too early."""
        return self.side if self.phase == "manual" else None

    @property
    def cruise_kph(self) -> float | None:
        return self.cfg.turn_kph if self.phase == "approach" else None

    def decel(self, v: float) -> float:
        """Deceleration (m/s², positive) needed to be down to turn_kph at start_m; 0 = openpilot's own cruise braking will do."""
        if self.phase != "approach" or self.dist is None or self.hold_accel(v) is not None:
            return 0.0
        v = self.approach_speed(v)
        need = (v * v - (self.cfg.turn_kph / 3.6) ** 2) / (2.0 * max(3.0, self.dist - self.cfg.start_m))
        return min(need, self.cfg.approach_decel_max) if need > 0.5 else 0.0

    def approach_speed(self, v: float) -> float:
        """Speed estimate v (m/s), capped by how fast the distance on screen counts down."""
        c, q = self.cfg, self._countdown
        if len(q) < 2 or self._now - q[0][0] < 0.8 * c.countdown_s or self._now - self.t_seen > 0.5:
            return v  # not enough readings yet, or the instruction is not being read right now
        counted = (q[0][1] - q[-1][1]) / (self._now - q[0][0])
        return min(v, max(counted + c.countdown_margin, c.countdown_floor * v))

    def hold_accel(self, v: float) -> float | None:
        """Slow enough for the corner: acceleration (m/s²) that settles at turn_kph; None = still too fast, or no approach.
        openpilot smooths its own speed over 2 s, so after the bridge has braked it goes on asking for -0.5 m/s²."""
        short = self.cfg.turn_kph / 3.6 - self.approach_speed(v)
        return min(0.8, max(-0.6, 0.5 * short)) if self.phase == "approach" and short > -self.cfg.hold_early else None

    def accel_limit(self, v: float) -> float | None:
        """Most acceleration (m/s²) openpilot gets while approaching the corner; never below -0.5 (throttle released), braking
        is decel()'s job. None = no approach."""
        if self.phase != "approach" or self.dist is None:
            return None
        ok = math.sqrt((self.cfg.turn_kph / 3.6) ** 2 + 2.0 * self.cfg.ease_decel * max(0.0, self.dist - self.cfg.start_m))
        return max(-0.5, 0.5 * (ok - self.approach_speed(v)))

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

    def resume(self, now: float, why: str) -> bool:
        """Handed over (cooldown), but openpilot did not take the car: follow the route line again."""
        if self.phase != "cooldown":
            return False
        self.t_lane = None
        self._go("exit", now, f"openpilot did not take over ({why}): following the route again")
        return True

    def _go(self, phase: str, now: float, why: str) -> None:
        if phase == "cooldown" and self.side in ("left", "right"):
            self.done = (self.side, now)
        self.phase, self.t_phase = phase, now
        self.t_next = None
        self.moved_s = 0.0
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
               corner_m: float | None = None, hold: bool = False, looking_back: bool = False, red: bool = False) -> str:
        """instr: TurnInstr (fresh) or None; heading_rad: car heading (left positive; camera heading − minimap arrow angle);
        desire_p: (unused, parameter kept); route_dir: bearing of the route-follow target (degrees, right positive,
        car-heading frame); lane_ok: openpilot sees lanes aligned with the heading; corner_m: how far from the ego car
        (along the line, m) the "corner toward the instructed side" is on the minimap route line.
        red: openpilot is being held at a red light: wait as long as that lasts.
        looking_back: the camera faces backwards (reversing out), the heading is half a turn off: it says nothing about the turn.
        Returns the current phase."""
        c = self.cfg
        if v_mps >= c.manual_still_v:
            self.moved_s += max(0.0, now - max(self._now, self.t_phase))
        self._now = now
        instr = self._filter(now, instr, v_mps)
        # cooldown: regardless of whether openpilot is engaged (it is disengaged anyway when the driver takes the turn)
        if self.phase == "cooldown":
            self.t_next = (self.t_next if self.t_next is not None else now) if engaged and self._is_next_turn(instr) else None
            if now - self.t_phase >= c.cooldown_s or (self.t_next is not None and now - self.t_next >= c.next_seen_s):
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
            el = now - self.t_phase
            if not looking_back:  # 12 of 168 recorded turns ended as "turned 180 deg" that way, the car still in front of the corner
                self.turned_deg = math.degrees(sign * (heading_rad - self.heading0))
            elif self.moved_s <= c.manual_max_s and el <= c.manual_cap_s:
                return self.phase
            if route_dir is not None and abs(route_dir) <= c.manual_done_dir and el >= c.manual_min_s and \
                    self.turned_deg >= c.manual_done_turned:
                self._finish(now, lane_ok, f"driver turn done (route ahead {route_dir:+.0f} deg, yaw {self.turned_deg:.0f} deg)")
            elif self.turned_deg >= c.manual_max_deg:
                self._finish(now, lane_ok, f"driver turn done (yaw {self.turned_deg:.0f} deg)")
            elif self.moved_s > c.manual_max_s or el > c.manual_cap_s:
                self._finish(now, lane_ok, f"driver turn timeout ({el:.0f} s, moving for {self.moved_s:.0f} s)")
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
            early_m = c.start_m + (v_mps * v_mps - (c.turn_kph / 3.6) ** 2) / (2.0 * c.approach_decel)
            if turnable and instr.dist_m <= max(c.approach_m, early_m):
                self.side, self.dist = instr.side, instr.dist_m
                self.hold_t = None
                self._countdown.clear()
                self._count(now)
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
                self._count(now)
            if self.dist is not None and self.dist <= c.start_m and corner_m is not None and corner_m <= c.corner_max_m:
                # openpilot is stopping (red light, stop line, lead car): do not take the turn yet, since route
                # following ignores traffic lights (2026-11-20, early-morning left turn on red). Turn once it wants to
                # go; wait at most hold_max_s (do not get stuck when the model
                # stops at an intersection without signals and never moves)
                if red or (hold and (self.hold_t is None or now - self.hold_t < c.hold_max_s)):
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
class LineLane:
    """Which lane does the game want us in? The GPS line says it: it is drawn in the lane we are in, and in the lane beside us as soon
    as the route needs that one (an exit-only lane, a lane that turns off).

    2026-12-31, all 250 drives since D178 (330 min of openpilot driving, line against openpilot's own plan 3-6 map metres ahead):
    three heaps, -0.3 (our lane), +1.3 (one lane left), -2.0 (one lane right), nothing in between; the same for the small car and
    the pickup. The words "keep left/right" are much coarser: of 42 lane changes made for them the line lay in our own lane in 32
    (nearly all without a lane to go to; D420 ended on the grass) and on the other side in 4 (D409: along the shoulder)."""

    usual_m: float = -0.3  # map metres, left positive
    beside_m: float = 1.1  # this far from the usual place: a lane beside us ...
    own_m: float = 0.8  # ... until it is this close again
    far_m: float = 4.0  # more than two lanes over: another road (D248: the other ramp, behind posts), not a lane to change to
    # The game works its route out anew every few seconds; the line can lie one lane over until then and jumps back at once: in 20
    # of 61 asks after 2.2-2.8 s. The ones that lead somewhere stay.
    hold_s: float = 3.0
    max_age_s: float = 1.0
    ahead_s: float = 3.5  # most of a lane change is done this long after the signal (D430, D432: across the line after 4.3 s)
    stays_m: float = 2.7  # the line is still one lane beside us there (1.1-2.7 map metres, two lanes: 3.3)
    off_m: float | None = None  # last reading: sideways distance from the usual place
    side: str | None = None  # "left" / "right": a lane beside us for hold_s; "own"; None: the line cannot be read
    lean: str | None = None  # the side of the last reading, at once
    room: bool = True  # lasts() of the last reading: time enough for a lane change
    read_t: float = -1e9
    _since: float = 0.0

    @staticmethod
    def beside(route_xy, path_x, path_y_left, k: float) -> float | None:
        """Sideways distance (map metres, left positive) from openpilot's plan to the line, median of 3-6 map metres ahead.
        route_xy: the line in the car frame in map metres; path: openpilot's plan in real metres; k: real metres per map metre."""
        if route_xy is None or len(route_xy) < 3 or not k or len(path_x) < 2:
            return None
        p = np.asarray(route_xy, float)
        p = p[np.argsort(p[:, 0])]
        if p[-1, 0] < 6.0:
            return None
        x = np.arange(3.0, 7.0)
        return float(np.median(np.interp(x, p[:, 0], p[:, 1]) - np.interp(x * k, path_x, path_y_left) / k))

    @classmethod
    def lasts(cls, route_xy, path_x, path_y_left, k: float, v_mps: float) -> bool:
        """Is the lane of the line still beside ours when a lane change that starts now is nearly over? Not if the roads part before:
        then an island, barrels or a crash cushion lie between (2027-01-01: 5 of 38 changes asked for in the recordings came too late;
        with the command given openpilot's plan went 2.5-4.8 m toward the island of D241). Posts between lanes that run side by side
        (D220) do not show in the line. A line that leaves the minimap before that place is judged by its end."""
        if route_xy is None or len(route_xy) < 3 or not k or len(path_x) < 2:
            return True
        p = np.asarray(route_xy, float)
        p = p[np.argsort(p[:, 0])]
        x = min(max(v_mps * cls.ahead_s / k, 6.0), p[-1, 0] - 1.0, path_x[-1] / k - 1.0) + np.array([-1.0, 0.0, 1.0])
        if x[0] < 3.0:
            return True
        off = float(np.median(np.interp(x, p[:, 0], p[:, 1]) - np.interp(x * k, path_x, path_y_left) / k))
        return abs(off - cls.usual_m) <= cls.stays_m

    def update(self, now: float, read_t: float, off_map_m: float | None) -> str | None:
        """read_t: when the line was read; off_map_m: beside() of that reading (None: not readable there)."""
        if read_t != self.read_t and off_map_m is not None and now - read_t < self.max_age_s:
            gap, self.read_t = read_t - self.read_t, read_t
            d = self.off_m = off_map_m - self.usual_m
            far = abs(d) >= (self.own_m if self.side in ("left", "right") else self.beside_m)
            lean = ("left" if d > 0 else "right") if far and abs(d) <= self.far_m else "own"
            if lean != self.lean or gap > self.max_age_s:
                self._since = read_t
            self.lean = lean
            self.side = lean if read_t - self._since >= self.hold_s - 0.05 or lean == "own" else "own"
        elif now - self.read_t > self.max_age_s:
            self.side = self.lean = self.off_m = None
        return self.side


@dataclass
class KeepConfig:
    trigger_m: float = 300.0  # within this distance of "keep left/right", start moving to the outermost lane on that side
    give_up_s: float = 2.5  # a junction or split this close: too late for sure; not more, D430 made it from about 3 s before the split
    min_kph: float = 35.0  # openpilot lane change minimum is 32 km/h
    blink_kph: float = 33.0  # below 32 km/h a blinker means "turn at the junction" to openpilot (patch 0005): switch it off
    outer_gap_m: float = 1.8  # lane line to road edge on this side < this → already in the outermost lane
    nudge_s: float = 0.5  # how long to nudge the steering wheel after signaling
    torque: int = 1600  # simulated driver torque (Civic threshold 1200; positive = left)
    max_changes: int = 3
    settle_s: float = 3.0  # wait this long after one lane change before deciding on another
    pin_m: float = 150.0  # so close to the destination the line leads to the lane the pin stands in: no lane change for that


class KeepAssist:
    """The lane the game wants (LineLane; the words "keep left/right" only while the line cannot be read) → use openpilot's own
    lane change (turn signal + steering nudge) to move to that side.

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
        self.slow = False
        self.last_event = ""

    @property
    def blinker(self) -> str | None:
        return self.side if self.phase in ("signal", "changing") and not self.slow else None

    def torque(self, now: float) -> int:
        if self.phase == "signal" and now - self.t_phase < self.cfg.nudge_s:
            return self.cfg.torque if self.side == "left" else -self.cfg.torque
        return 0

    def _go(self, phase: str, now: float, why: str = "") -> None:
        self.phase, self.t_phase = phase, now
        if why:
            self.last_event = why

    def _wanted(self, instr, line_side: str | None, lean: str | None, left_m: float | None) -> tuple[str | None, str]:
        """(side, reason) of the lane the game wants now; (None, "") = the one we are in."""
        c = self.cfg
        words = (instr is not None and getattr(instr, "kind", "") == "keep" and instr.side in ("left", "right")
                 and instr.dist_m is not None and instr.dist_m <= c.trigger_m)
        if line_side is None:
            return (instr.side, f"keep {instr.side} in {instr.dist_m:.0f} m") if words else (None, "")
        if left_m is not None and left_m < c.pin_m:
            return None, ""
        if words and instr.side == lean:
            return instr.side, f"keep {instr.side} in {instr.dist_m:.0f} m, GPS line one lane to the {lean}"
        return (line_side, f"GPS line one lane to the {line_side}") if line_side in ("left", "right") else (None, "")

    def update(self, now: float, instr, v_mps: float, engaged: bool, outer_gap: float | None,
               lc_state: int, left_yellow: bool = False, line_side: str | None = None, lean: str | None = None,
               beside=(), left_m: float | None = None, room: bool = True) -> str:
        """outer_gap: "lane line to road edge" distance on the wanted side (m, None = not visible); lc_state:
        modelV2.meta.laneChangeState; left_yellow: the line immediately to the left is yellow (center line of a two-way
        road) → the left is the oncoming lane, no lane change to the
        left (2026-11-20: crossed the double yellow on a two-lane road). line_side, lean: LineLane; beside: sides on which a vehicle
        is alongside (crossing.alongside), no change starts toward it; left_m: metres to the destination; room: LineLane.lasts."""
        c = self.cfg
        want, why = self._wanted(instr, line_side, lean, left_m) if engaged else (None, "")
        self.slow = v_mps * 3.6 < c.blink_kph
        if engaged and self.phase == "changing" and want != self.side:
            want = self.side  # the line jumps over with us while we change: finish it
        if want is None:
            if self.phase:
                self._go("", now, "keep done" if self.phase in ("hold", "settle") else "keep cancelled")
            self.side, self.changes = None, 0
            return self.phase
        if self.side != want:
            self.side, self.changes = want, 0
            self._go("", now)
        outermost = outer_gap is not None and outer_gap < c.outer_gap_m
        next_m = getattr(instr, "dist_m", None)  # to the next junction or split, whichever way it leads
        if self.side == "left" and left_yellow and self.phase in ("", "signal"):
            if self.phase == "signal" or self.last_event != "keep left: the line on the left is yellow (oncoming lane)":
                self._go("hold", now, "keep left: the line on the left is yellow (oncoming lane)")
            return self.phase
        if self.phase == "":
            if outermost:
                self._go("hold", now, f"keep {self.side}: already in the outer lane")
            elif self.side in beside:
                self.last_event = f"keep {self.side}: a vehicle is beside us there -> waiting"
            elif v_mps * 3.6 < c.min_kph or self.changes >= c.max_changes:
                pass
            elif not room or (next_m is not None and next_m < v_mps * c.give_up_s):
                self.last_event = f"keep {self.side}: the roads part ahead, too late to change lanes"
            else:
                self._go("signal", now, f"{why}: lane change {self.changes + 1}")
        elif self.phase == "signal":
            if lc_state >= 2:  # laneChangeStarting / Finishing
                self._go("changing", now)
            elif self.side in beside:  # it came up just now, openpilot has not started yet
                self._go("", now, f"keep {self.side}: a vehicle is beside us there -> waiting")
            # openpilot has not started the change (too slow, car alongside…) → cancel the signal, retry later
            elif now - self.t_phase > 3.0 or self.slow:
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
