#!/usr/bin/env python3
"""The car's own AEB (automatic emergency braking): a real car's AEB is independent
of openpilot, and so is this one; it belongs to the "car" compatibility layer.

Why it's needed: the virtual camera (gta-vcam) projects the chase camera onto the ground. A lead car that is too close has
two problems:
- its lower half is hidden by our own roof in the chase frame and is replaced by old road through temporal hole filling;
- its body is smeared into a big blur by the ground projection.
As a result openpilot's model can't tell it is a car, decides "no lead" while queued at a red light, and accelerates into
it (measured 2026-11-20).

Method: run YOLO on the raw chase frame to find cars and people on the path ahead, and estimate the distance from our
front bumper (gap).
- Distance: if the object's bottom (ground contact) is visible, use ground geometry. If the bottom is hidden by our own car
  (< about 20 m):
  - vehicles use the width ratio: compared with our own car's width,
    a car of the same width looks narrower the farther it is;
  - people and motorbikes use the top ray: assume a height of 1.6 m.
- Decision: gap < max(minimum distance, speed × TTC) → brake; a bit farther → cut throttle. After the condition clears,
  hold for hold_s before releasing.
- No L2 at standstill: in GTA, L2 while stopped means reverse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Rect = tuple[float, float, float, float]  # normalized (x0, y0, x1, y1)
VEHICLES = ("car", "truck", "bus")
SMALL = ("person", "motorcycle", "bicycle")
CONES = ("cone",)  # opbridge/cones.py: cones, barrels, construction barriers (colour detection, daytime)


@dataclass
class AebConfig:
    conf: float = 0.30
    # assumed car width for the width ratio (trucks are wider → estimated closer, i.e. conservative)
    car_width_m: float = 1.8
    small_height_m: float = 1.6  # height of people and motorbikes (with rider)
    ego_len_m: float = 4.5  # our own car's length (rear to front bumper)
    # path half-width: object's inner edge less than this from our centre line (our own half-width is 0.9)
    corridor_m: float = 1.0
    # cap on half-width derived from box width: a car seen at an angle includes its side and
    # is wider than it is (measured at night: a car in the next lane was counted in the path)
    max_half_w_m: float = 1.0
    # bottom visible but closer than our front bumper by more than
    # this → beside or behind (side by side in the next lane), ignored
    beside_m: float = 0.5
    # Keep enough distance from the lead when queuing: 2026-11-20 the lead stopped 5–7 m ahead (hidden by our roof, YOLO
    # flickering), openpilot didn't see it and asked for +2 m/s² to pull away → slowly pushed into it → the lead driver got
    # out, dragged the protagonist out and beat them up (GTA road rage). The second round on the bridge was the same story
    min_gap_m: float = 4.0  # always brake to a stop this close
    ttc_brake_s: float = 1.6  # gap < v × this → brake
    ttc_cut_s: float = 2.6  # gap < v × this (or < cut_gap_m) → cut throttle
    cut_gap_m: float = 9.0
    # At low speed remember close cars for a while: YOLO flickers on a lead hidden
    # by our roof, and the moment detection drops openpilot's throttle goes through
    near_m: float = 10.0
    near_memory_s: float = 2.0
    near_v: float = 4.0  # use the memory only below this speed (m/s)
    hold_s: float = 0.6  # keep acting this long after the condition clears
    max_age_s: float = 0.5  # ignore stale detections (don't keep braking when the YOLO thread stalls)
    brake: float = 0.7  # brake strength (L2)
    still_v: float = 0.6  # below this speed count as stopped: no L2 (it would become reverse)
    # box bottom must be this far below our roof (fraction of frame height) to be sure it is hidden by our car
    hidden_margin: float = 0.02
    # box height/width below this = only the top half is visible (hidden); a whole car seen from behind is about 0.6–0.9
    truncated_hw: float = 0.45
    # "Hidden by our own car" requires most of its width inside our car box (overlap ÷ the narrower of the two widths).
    # Measured 2026-11-20: a pickup in the next lane ahead right had its box centre right on the edge of our car box (47%
    # overlap) and its bottom 3% below our roof → treated as hidden, width ratio gave 0 m → hard braking at 26 km/h
    hidden_overlap: float = 0.6
    own_part_w: float = 0.75  # hidden box width ≥ ego box width × this, and within the ego box's left/right extent →
    # …and the box bottom reaches at least this far into the ego box (fraction of
    # frame height) → the other half of our own vehicle (tractor-trailer split in two)
    own_part_overlap: float = 0.01
    # When the box bottom reaches deep into the ego box (≥ own_part_deep) relax the width threshold to own_part_w_deep:
    # 2026-11-27 round 23, with the trailer dropped from the tractor, the sleeper box was only 0.72× the ego box and reached
    # 0.10 in → taken for a truck at 0 m. A real lead hidden by the cargo box (0.66×) only reaches 0.04 in
    own_part_w_deep: float = 0.62
    own_part_deep: float = 0.08
    # Hard braking at high speed needs corroboration from openpilot's own lead (like radar + camera fusion in real AEB).
    # Measured at 70 km/h on 2026-11-20: in curves the chase camera lags the car's heading and lateral estimates are off;
    # a car 14 m away in the next lane was counted in the path → hard braking at 72 km/h. Close range (lead hidden by our
    # roof) and low speed still brake directly
    confirm_v: float = 8.0  # corroboration required only above this speed (m/s)
    confirm_free_m: float = 6.0  # always trust ourselves this close
    confirm_tol_m: float = 5.0  # openpilot's lead distance within max(this, 40%) of ours = the same car
    # Which way to go around when recovering from stuck: an obstacle seen within side_memo_m in the last side_memo_s seconds
    # that was off to one side → go the other way (stuck_side). When recovery triggers AEB is no longer braking (otherwise
    # it wouldn't count as "throttle but not moving"), and the
    # blocking object is usually hidden by our own car → needs memory.
    # 2026-11-23, 397 recoveries in the game: 54 had seen an obstacle within 5 m in the previous 10 s, mostly more than 3 s
    # earlier; the first recovery succeeded 58% (15/26) going around the other side of it, 47% (9/19) going towards it
    side_memo_s: float = 10.0
    side_memo_m: float = 5.0
    side_min_lat_m: float = 0.3  # closer to centre than this: no idea which way to go around


@dataclass(frozen=True)
class Cam:
    """Chase camera (projection parameters only): focal length
    (px), image size, height above ground, pitch (down positive)."""

    focal: float
    width: int
    height: int
    height_m: float
    pitch_deg: float

    def ground_dist(self, y_px: float) -> float:
        """Horizontal distance (m) from the camera to the ground point at image row y; above the horizon → inf."""
        ang = math.radians(self.pitch_deg) + math.atan2(y_px - self.height / 2, self.focal)
        return self.height_m / math.tan(ang) if ang > math.radians(0.3) else math.inf


@dataclass(frozen=True)
class Obstacle:
    name: str
    conf: float
    gap_m: float  # distance from our front bumper (≥ 0)
    lat_m: float  # lateral offset (right positive)
    how: str  # "ground" / "width" / "top"
    box: Rect


def _iou(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside(a: Rect, b: Rect) -> float:
    """Fraction of a's area that lies inside b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


class GroundMemo:
    """Boxes whose distance was recently measured from their ground contact. When the bottom is hidden by our own car, the
    only estimate is the width ratio, which assumes the lead is as wide as us and facing us squarely; a long vehicle seen at
    an angle (tanker, bus) has a very wide box → estimated too close. 2026-11-21 round 70: a tanker 15 m away across the
    intersection had its bottom alternately visible and hidden by the cargo box; ground contact gave 14–15 m, the width
    ratio 0 m → AEB held the car at the intersection and route following couldn't pull away.
    Same object (left, right and top edges match) with a ground-contact distance within keep_s → use that distance."""

    def __init__(self, keep_s: float = 1.5, x_tol: float = 0.02, top_tol: float = 0.025) -> None:
        self.keep_s, self.x_tol, self.top_tol = keep_s, x_tol, top_tol
        self.items: list[tuple[float, Rect, float]] = []  # (time, box (normalized), ground distance from camera m)

    def add(self, t: float, box: Rect, dist: float) -> None:
        self.items = [it for it in self.items if t - it[0] <= self.keep_s][-60:]
        self.items.append((t, box, dist))

    def lookup(self, t: float, box: Rect) -> float | None:
        best = None
        for t0, b, dist in self.items:
            if t - t0 > self.keep_s or t0 > t:
                continue
            if abs(b[0] - box[0]) <= self.x_tol and abs(b[2] - box[2]) <= self.x_tol and abs(b[1] - box[1]) <= self.top_tol:
                if best is None or t0 > best[0]:
                    best = (t0, dist)
        return None if best is None else best[1]


def obstacles(dets, ego: Rect, cam: Cam, cfg: AebConfig, heading_deg: float = 0.0,
              curv: float = 0.0, memo: GroundMemo | None = None, t: float | None = None) -> list[Obstacle]:
    """Detections → objects on the path ahead (nearest first). ego =
    YOLO box of our own car in the frame (normalized, no extra margin).
    heading_deg: car heading relative to the camera (minimap arrow angle,
    right positive); curv: planned path curvature (1/m, right positive).
    The path corridor follows the car's heading and bends with the curvature: in curves the camera lags the heading by a few
    degrees while the road keeps turning, so a straight-ahead corridor takes in cars in the next lane (2026-11-20 round 4:
    28 interventions, half with lateral position at ±1.8 m), while cars actually on the curved path fall outside it."""
    W, H, f = cam.width, cam.height, cam.focal
    d_rear = cam.ground_dist(ego[3] * H)  # our own car's rear ground contact
    if not math.isfinite(d_rear):
        return []
    d_front = d_rear + cfg.ego_len_m
    ego_w_px = max(1.0, (ego[2] - ego[0]) * W)
    ego_cx = 0.5 * (ego[0] + ego[2]) * W
    out: list[Obstacle] = []
    for d in dets:
        if d.conf < cfg.conf or d.name not in VEHICLES + SMALL + CONES:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        box = (x0 / W, y0 / H, x1 / W, y1 / H)
        if _iou(box, ego) > 0.35 or (box[3] >= ego[3] - 0.03 and abs(0.5 * (box[0] + box[2]) - 0.5 * (ego[0] + ego[2])) < 0.08):
            continue  # our own car
        if _inside(box, ego) > 0.6:
            continue  # mostly inside our own car box: the driver in the rear window (the player), things on the roof
        if y1 > (ego[3] + 0.02) * H:
            continue  # ground contact closer to the camera than our rear → beside or behind
        cx = 0.5 * (x0 + x1)
        # Bottom below our roof and box centre within our car's left/right extent → hidden straight ahead (a car overtaking
        # in the next lane has its centre outside). If the box bottom only just touches the roof line (less than 2% of frame
        # height), also check the shape: a really hidden car shows only its top half, so the box is flat; a normal shape
        # (wheels visible) means it is far beyond the roof, so use ground contact. Measured 2026-11-20: an SUV parked at an
        # angle 10 m away had its box bottom 0.3% below the roof, was treated as hidden, width ratio gave 0.1 m → AEB
        # held the brake for 8 seconds
        ov = max(0.0, min(x1, ego[2] * W) - max(x0, ego[0] * W)) / max(1.0, min(x1 - x0, (ego[2] - ego[0]) * W))
        under_roof = y1 >= ego[1] * H and ego[0] * W <= cx <= ego[2] * W and ov >= cfg.hidden_overlap
        truncated = (y1 - y0) < cfg.truncated_hw * (x1 - x0)
        hidden = under_roof and (y1 >= (ego[1] + cfg.hidden_margin) * H or truncated)
        deep = y1 >= (ego[1] + cfg.own_part_deep) * H
        if hidden and d.name in VEHICLES and (x1 - x0) >= (cfg.own_part_w_deep if deep else cfg.own_part_w) * ego_w_px \
                and x0 >= (ego[0] - 0.005) * W and x1 <= (ego[2] + 0.005) * W \
                and y1 >= (ego[1] + cfg.own_part_overlap) * H:
            # "Hidden" by our roof yet as wide as our car (≥ 0.7×) and entirely within our car box's left/right extent:
            # it is the other half of our own vehicle. YOLO splits a tractor-trailer / tall vehicle into two boxes
            # (sleeper on top as truck, bottom half as car) and only one is picked as ego → the other half becomes a
            # lead at 0 m and AEB won't let go (2026-11-21 rounds 55 and 56). A lead really hidden by our roof is ahead
            # of our bumper, a car of the same width looks about 0.55–0.6× as wide, and its box bottom, cut off by the
            # roof, stops at the roof line (it doesn't reach into our car box)
            continue
        if hidden and d.name in CONES:
            continue  # a "cone" hidden by our own roof must be part of our own car (taillights, orange paint)
        if not hidden:
            dist, how = cam.ground_dist(y1), "ground"
            if memo is not None and t is not None and math.isfinite(dist):
                memo.add(t, box, dist)
        elif d.name in VEHICLES:
            dist, how = d_rear * ego_w_px / max(1.0, x1 - x0), "width"
            seen = memo.lookup(t, box) if (memo is not None and t is not None) else None
            if seen is not None:
                dist, how = seen, "ground(seen)"
        else:
            ang = math.radians(cam.pitch_deg) + math.atan2(y0 - H / 2, f)
            dist = (cam.height_m - cfg.small_height_m) / math.tan(ang) if ang > math.radians(0.3) else d_front
            how = "top"
        if not math.isfinite(dist):
            continue
        if how == "ground" and dist < d_front - cfg.beside_m:
            # side by side or behind (objects whose bottom is hidden are always
            # ahead of our rear and overlap left/right → this rule doesn't apply)
            continue
        lat = (0.5 * (x0 + x1) - ego_cx) * dist / f
        s_ahead = max(0.0, dist - d_rear - 0.5 * cfg.ego_len_m)  # how far ahead of the body centre (approximate)
        # extrapolate the curvature only out to 2 m: path curvature changes farther out
        # (2026-11-20 recording: a car on a curve 35 m away was pushed 4 m out of the corridor)
        lat -= s_ahead * math.tan(math.radians(heading_deg)) + max(-2.0, min(2.0, 0.5 * curv * s_ahead * s_ahead))
        half_w = min(cfg.max_half_w_m, 0.5 * (x1 - x0) * dist / f)
        if abs(lat) - half_w > cfg.corridor_m:
            continue
        out.append(Obstacle(d.name, float(d.conf), max(0.0, dist - d_front), lat, how, box))
    out.sort(key=lambda o: o.gap_m)
    return out


class Aeb:
    """Nearest obstacles (updated by the YOLO thread) + speed →
    mode: "" (no intervention) / "cut" (cut throttle) / "brake"."""

    def __init__(self, cfg: AebConfig | None = None) -> None:
        self.cfg = cfg or AebConfig()
        self.obs: Obstacle | None = None
        self.obs_t = -1e9
        self.mode = ""
        self._until = {"brake": -1e9, "cut": -1e9}
        self.near_t = -1e9  # last time a close (< near_m) obstacle was seen
        # for obstacles(): boxes with a hidden bottom reuse the ground-contact distance just measured
        self.memo = GroundMemo()
        self.near_obs: tuple[float, Obstacle] | None = None  # last obstacle seen within side_memo_m

    def observe(self, t: float, obs: list[Obstacle], forward: bool = True) -> None:
        """forward = False: the camera isn't facing forward (holding R3 to look back during
        recovery) → what it sees is behind the car, left/right swapped; not stored in near_obs."""
        self.obs = obs[0] if obs else None
        self.obs_t = t
        if forward and self.obs is not None and self.obs.gap_m < self.cfg.side_memo_m:
            self.near_obs = (t, self.obs)

    def stuck_side(self, now: float) -> float | None:
        """Which way to go around when stuck (StuckRecovery's side_hint): the
        recent close obstacle was to the right → +1 (go left), to the left → −1."""
        c = self.cfg
        if self.near_obs is None or now - self.near_obs[0] > c.side_memo_s:
            return None
        lat = self.near_obs[1].lat_m
        return None if abs(lat) < c.side_min_lat_m else (1.0 if lat > 0 else -1.0)

    def update(self, now: float, v: float, op_lead_m: float | None = None) -> str:
        """op_lead_m: openpilot's lead distance (radarState.leadOne.dRel; None if none)."""
        c = self.cfg
        o = self.obs if now - self.obs_t <= c.max_age_s else None
        v = max(0.0, v)
        if o is not None:
            confirmed = (v < c.confirm_v or o.gap_m < c.confirm_free_m
                         or (op_lead_m is not None and abs(op_lead_m - o.gap_m) <= max(c.confirm_tol_m, 0.4 * o.gap_m)))
            if o.gap_m < max(c.min_gap_m, v * c.ttc_brake_s) and confirmed:
                self._until["brake"] = now + c.hold_s
            if o.gap_m < max(c.cut_gap_m, v * c.ttc_cut_s):
                self._until["cut"] = now + c.hold_s
            if o.gap_m < c.near_m:
                self.near_t = now
        if v < c.near_v and now - self.near_t < c.near_memory_s:
            self._until["cut"] = max(self._until["cut"], now + 0.05)  # a car was close just now: hold off the throttle
        self.mode = "brake" if now < self._until["brake"] else "cut" if now < self._until["cut"] else ""
        return self.mode

    def pedals(self, thr: float, brk: float, v: float) -> tuple[float, float]:
        """openpilot throttle/brake → values after AEB intervention (steering untouched)."""
        if self.mode == "brake":
            return 0.0, (self.cfg.brake if v > self.cfg.still_v else 0.0)
        if self.mode == "cut":
            return 0.0, brk
        return thr, brk

    def describe(self) -> str:
        if not self.mode or self.obs is None:
            return ""
        return f"AEB {self.mode}: {self.obs.name} {self.obs.gap_m:.1f} m ({self.obs.how})"


@dataclass
class ParkedObstacleHandoff:
    """openpilot engaged and AEB held against something ahead for
    too long → hand over to route following (reverse around it).

    - The timer only looks at "stopped (< 0.3 m/s) + AEB braked in the last 2 s": AEB detection flickers, so it must not
      reset the timer (2026-11-20 round 16: stuck against a tractor on a farm for over 100 s).
    - A brief flash of lane lines must not reset it either (2026-11-22 round 89: an illegally parked van blocked the lane,
      openpilot saw the lane on and off, and AEB braked for over 2 minutes without handing over). No lane seen in the last
      5 s → hand over after 25 s; lane visible (possibly queuing in a lane) → 60 s.
    - For 30 s after handing over, don't hand back to openpilot just because a lane is visible (otherwise it stops against
      the same car again, waits another 60 s, and loops forever).
    """

    no_lane_s: float = 25.0
    in_lane_s: float = 60.0
    lane_gap_s: float = 5.0
    aeb_gap_s: float = 2.0
    keep_route_s: float = 30.0
    hold_t: float | None = None
    lane_t: float = -1e9
    aeb_t: float = -1e9
    handoff_t: float = -1e9

    def update(self, now: float, engaged: bool, v: float, aeb_braking: bool, lane_visible: bool,
               can_fire: bool = True) -> str | None:
        """Call every step; returns the reason when it's time to hand over to route
        following ('no lane in sight' / 'in a lane') and records the handover time.
        can_fire=False (already route following): only update the timers, don't hand over."""
        if aeb_braking:
            self.aeb_t = now
        if lane_visible:
            self.lane_t = now
        hold = engaged and v < 0.3 and now - self.aeb_t < self.aeb_gap_s
        self.hold_t = (self.hold_t if self.hold_t is not None else now) if hold else None
        held = self.held(now)
        no_lane = now - self.lane_t > self.lane_gap_s
        if can_fire and (held > self.no_lane_s and no_lane or held > self.in_lane_s):
            self.handoff_t = now
            self.hold_t = None
            return "no lane in sight" if no_lane else "in a lane"
        return None

    def held(self, now: float) -> float:
        return now - self.hold_t if self.hold_t is not None else 0.0

    @property
    def holding(self) -> bool:
        return self.hold_t is not None

    def keep_route(self, now: float) -> bool:
        """Just handed over: route following reverses around first; don't hand back to openpilot right away."""
        return now - self.handoff_t < self.keep_route_s
