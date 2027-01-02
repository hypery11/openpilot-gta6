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
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from opbridge.egocar import EgoFinderConfig, only_part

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
    # lowest visible edge closer than our front bumper by more than
    # this → beside us, behind us or a part of our own car, ignored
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
    # A vehicle box mostly inside our own car box is dropped as part of us, unless its middle is this far off ours (fraction of our
    # width). 2026-12-19 (D16): a wide pickup hid the right half of a car waiting ahead on the left edge of the lane; the car was
    # dropped for 1.7 s, we ran into it at 14 km/h, its driver got out and we were wanted
    inside_off: float = 0.22
    # Our own car seen in pieces (whole_ego)
    part_conf: float = 0.25
    part_cx: float = 0.12  # box centre this close to the middle of the picture
    part_rows: float = 0.05  # left and right half: top and bottom edges agree this well
    part_max_w_m: float = 2.0  # both halves together (with a neighbour swallowed by mistake: 2.2-2.3 m)
    part_bottom: float = 0.95  # a box reaching lower is a car right behind us, not a part of ours
    # 2026-12-19 (D24, our dark red pickup at night): 0.77 overlap and a tailgate top 0.2 m too far kept cab and tailgate apart,
    # the brake was held for our own car for 30 s from the start
    part_overlap: float = 0.7  # cab and tailgate: overlap of the narrower one's width
    part_slack_m: float = 1.0  # the tailgate's top edge may hide the road this far beyond our bumper
    part_rear_m: float = 2.0  # a box ending this much farther away than a typical car's rear is only our cab (own_box)
    own_part_deep: float = 0.08
    # Hard braking at high speed needs corroboration from openpilot's own lead (like radar + camera fusion in real AEB).
    # Measured at 70 km/h on 2026-11-20: in curves the chase camera lags the car's heading and lateral estimates are off;
    # a car 14 m away in the next lane was counted in the path → hard braking at 72 km/h. Close range (lead hidden by our
    # roof) and low speed still brake directly. So does a box that grows fast (Aeb.closing): 2027-01-02 (D438) openpilot saw no lead
    # in a motorcyclist 14 m ahead. Replay of 63 drives: 2 full brakes more, the other one for a person at the roadside
    confirm_v: float = 8.0  # corroboration required only above this speed (m/s)
    confirm_free_m: float = 6.0  # always trust ourselves this close
    confirm_tol_m: float = 5.0  # openpilot's lead distance within max(this, 40%) of ours = the same car
    # A car that overtook us, cut back in and is pulling away needs no brake: 2026-12-19, twice in one night drive, AEB braked
    # to a standstill on the road for a car 2 m ahead that was already 18 m away a second later. Same car (linked boxes), gap
    # grown by away_gain_m AND box narrower by away_shrink within away_s -> throttle off only; never below min_gap_m
    away_gain_m: float = 1.0
    away_shrink: float = 0.07
    away_s: float = 0.9
    # A car that openpilot itself follows is openpilot's: ttc_brake_s and ttc_cut_s look at our own speed only, as if the car ahead
    # stood still. 2026-12-20 (D43, 60 km/h motorway traffic): five full brakes in 6 km for cars as fast as we were, and the throttle
    # was cut at every normal following distance (openpilot keeps about 1.45 s, the cut starts at 2.6 s). Only above confirm_v, only
    # if openpilot is this sure of the same car, and only while there is room for the speed difference (Aeb.room):
    follow_prob: float = 0.9
    follow_brake_s: float = 0.2  # room(this) → no full brake, throttle off only
    follow_cut_s: float = 0.9  # room(this) → no action at all
    follow_ttc_s: float = 4.0  # our own box of it grows as if we were there sooner than this → not left to openpilot
    # 2026-12-24 (D269, D199): false full brakes for cars openpilot followed at prob 0.52-0.57 (D269: a car ~35 m away read as
    # 14 m beyond a crest). Replay of 105 full brakes >= 29 km/h (scratch/op10/aeb_follow_slow.py): a plain lower follow_prob
    # brakes later for a real braking pickup (D141, gap 2.4 -> 1.8 m), but a lower prob only for a lead that is not closing in
    # (at most follow_steady_dv slower than us) avoids 22 more brakes with none closer (smallest gap 7.1 m).
    follow_prob_steady: float = 0.5
    # 2026-12-25 (D329): 1.0 -> 2.0. A car that had just overtaken us cut in 25 m ahead and pulled away, but openpilot's first
    # speed estimate of it was 1.3-1.6 m/s below ours (prob 0.64) -> full brake 57 -> 47 km/h for nothing; the same on 12-24 18:50
    # (box truck cutting in at 15 m, read 1.4 m/s slower, 61 -> 35 km/h). Of 13 full brakes since 12-24 09:00 these two were the
    # only ones in that band. Closed-loop replay of the 105 recorded full brakes (aeb_dv_replay.py): 1 more avoided, 3 later,
    # one gap 0.5 m smaller (11.4 -> 10.9 m), every changed event stays >= 10.3 m away.
    follow_steady_dv: float = 2.0  # m/s
    # Which way to go around when recovering from stuck: an obstacle seen within side_memo_m in the last side_memo_s seconds
    # that was off to one side → go the other way (stuck_side). When recovery triggers AEB is no longer braking (otherwise
    # it wouldn't count as "throttle but not moving"), and the
    # blocking object is usually hidden by our own car → needs memory.
    # 2026-11-23, 397 recoveries in the game: 54 had seen an obstacle within 5 m in the previous 10 s, mostly more than 3 s
    # earlier; the first recovery succeeded 58% (15/26) going around the other side of it, 47% (9/19) going towards it
    side_memo_s: float = 10.0
    side_memo_m: float = 5.0
    side_min_lat_m: float = 0.3  # closer to centre than this: no idea which way to go around


OWN_CAR_M = ("ego_len_m", "beside_m", "part_max_w_m", "part_slack_m", "part_rear_m")


def own_car_lengths(cfg: AebConfig, k: float) -> AebConfig:
    """The lengths of our own car for this vehicle's chase camera, k times as high and as far away as the one they were measured with
    (3.1 m): the game puts the camera so that every vehicle fills about the same part of the picture. 2026-12-30 (D414): since the
    camera height follows the vehicle, the pickup's front was taken 2 m too far back; its own cab was "a car 2.3 m ahead", the brake
    was held for most of the first 60 s. Checked with a stop line: nose at 18.7, taken at 16.5, now 19.4 (3.1 m geometry x 1.64)."""
    return cfg if k == 1.0 else replace(cfg, **{n: getattr(cfg, n) * k for n in OWN_CAR_M})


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


def whole_ego(dets, ego: Rect, cam: Cam, cfg: AebConfig) -> Rect:
    """Our own car when YOLO saw it in pieces: the box picked as ours plus the pieces that belong to it.

    2026-12-19 (D14, heavy pickup against the sun): the tailgate and the cab were two boxes, at times the tailgate itself was
    split into left and right. The cab then counted as a car 0 m ahead: throttle cut and brake 0.7 on an empty road. The
    long-term box in the vision thread could not help, it is only measured from 2 m/s up.

    Cab on top: a box is too low to be a whole car when the road in front of our own bumper would be visible above its top
    edge. Only then a box resting on it, not reaching farther than our own bumper, is taken as ours. The roof of a whole car
    (even a low one) hides the road well beyond the bumper, so a real lead behind it is never swallowed.
    Halves: side by side in the same rows, together no wider than one car and closer to the middle than the picked one."""
    W, H = cam.width, cam.height
    if ego[3] >= cfg.part_bottom:
        return ego
    boxes = [ego] + [b for d in dets if d.name in VEHICLES and d.conf >= cfg.part_conf
                     for b in [(float(d.xyxy[0]) / W, float(d.xyxy[1]) / H, float(d.xyxy[2]) / W, float(d.xyxy[3]) / H)]
                     if abs(0.5 * (b[0] + b[2]) - 0.5) < cfg.part_cx and b[3] < cfg.part_bottom and _iou(b, ego) < 0.95]

    def off(b: Rect) -> float:
        return abs(b[0] + b[2] - 1.0)

    def joined(a: Rect, b: Rect) -> Rect | None:
        low, up = (a, b) if a[3] >= b[3] else (b, a)
        d_rear = cam.ground_dist(low[3] * H)
        if not math.isfinite(d_rear):
            return None
        both = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        overlap = min(a[2], b[2]) - max(a[0], b[0])
        narrow = min(a[2] - a[0], b[2] - b[0])
        bumper = d_rear + cfg.ego_len_m
        halves = (abs(a[3] - b[3]) < cfg.part_rows and abs(a[1] - b[1]) < cfg.part_rows and -0.01 < overlap < 0.5 * narrow
                  and off(both) < min(off(a), off(b)) and (both[2] - both[0]) * W * d_rear / cam.focal <= cfg.part_max_w_m)
        cab = (overlap > cfg.part_overlap * narrow and up[2] - up[0] <= 1.1 * (low[2] - low[0]) and up[3] >= low[1] - 0.01
               and cam.ground_dist(low[1] * H) < bumper + cfg.part_slack_m and cam.ground_dist(up[3] * H) < bumper + cfg.part_slack_m)
        return both if halves or cab else None

    i = 0
    while i < len(boxes):  # boxes[0] is always the one with the picked box in it
        for k in range(i + 1, len(boxes)):
            both = joined(boxes[i], boxes[k])
            if both is not None:
                boxes[i] = both
                del boxes[k]
                i = -1  # a bigger piece may fit others now
                break
        i += 1
    return boxes[0]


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


TYPICAL_EGO: Rect = (0.40, 0.52, 0.60, 0.84)  # a sedan's box in the chase camera, until our own car is measured


def own_box(seen: Rect | None, measured: Rect | None, cam: Cam, cfg: AebConfig) -> Rect:
    """Our own car's box for the emergency brake, from this picture (whole_ego) and the long-term measurement.

    Measured: both together. YOLO splits a semi truck's cab into two boxes (lower "car", upper sleeper "truck"); picking only
    one leaves the other half seen as "a lead car hidden by our roof" at 0 m → AEB keeps braking (2026-11-21 run 55: the semi
    stood before an intersection for 3 minutes). A real lead car shows above the roof line, mostly outside the union box, so it
    is unaffected.
    Not measured yet (that needs 2 m/s): a box that ends well beyond a car's rear is only our cab, the dark tailgate was not
    seen. Its roof line is right, the sides and the rear are taken from a typical car. Without this the tailgate, seen in the next
    picture, was a car 0 m ahead, we never reached 2 m/s and were never measured (2026-12-19, D24)."""
    if seen is None:
        return measured or TYPICAL_EGO
    if measured is not None:
        if _iou(seen, measured) > 0.2:
            return (min(seen[0], measured[0]), min(seen[1], measured[1]), max(seen[2], measured[2]), max(seen[3], measured[3]))
        return seen
    rear = cam.ground_dist(seen[3] * cam.height)
    if not math.isfinite(rear) or rear > cam.ground_dist(TYPICAL_EGO[3] * cam.height) + cfg.part_rear_m:
        return (min(seen[0], TYPICAL_EGO[0]), seen[1], max(seen[2], TYPICAL_EGO[2]), TYPICAL_EGO[3])
    if only_part(seen, EgoFinderConfig()):  # the other way round: only the tailgate, the cab above it is ours as well (2026-12-30, D414)
        return (min(seen[0], TYPICAL_EGO[0]), TYPICAL_EGO[1], max(seen[2], TYPICAL_EGO[2]), max(seen[3], TYPICAL_EGO[3]))
    return seen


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
        if _inside(box, ego) > 0.6 and not (d.name in VEHICLES and abs(0.5 * (x0 + x1) - ego_cx) > cfg.inside_off * ego_w_px):
            continue  # mostly inside our own car box: the driver in the rear window (the player), things on the roof
        if cam.ground_dist(y1) < d_front - cfg.beside_m:
            # Nothing ahead of our bumper can show anything below the road at our bumper: this is beside us, behind us or a
            # part of our own car. 2026-12-19 (D29, dark pickup at night): YOLO saw the left half of our tailgate as a car, the
            # width ratio put it 4-6 m ahead; throttle off for 67 of 165 s on an empty road, 40 s of it at a green light
            continue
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
        self._track: deque = deque(maxlen=16)  # the nearest obstacle while it is the same one: (time, gap, box)

    def observe(self, t: float, obs: list[Obstacle], forward: bool = True) -> None:
        """forward = False: the camera isn't facing forward (holding R3 to look back during
        recovery) → what it sees is behind the car, left/right swapped; not stored in near_obs."""
        self.obs = obs[0] if obs else None
        self.obs_t = t
        if forward and self.obs is not None and self.obs.gap_m < self.cfg.side_memo_m:
            self.near_obs = (t, self.obs)
        if self.obs is not None:
            if self._track and (t - self._track[-1][0] > 0.4 or _iou(self._track[-1][2], self.obs.box) < 0.3):
                self._track.clear()  # a different car
            self._track.append((t, self.obs.gap_m, self.obs.box))

    def pulling_away(self, now: float) -> bool:
        """The nearest obstacle is a car leaving us behind: both its distance and its apparent width say so."""
        c = self.cfg
        a = [x for x in self._track if now - x[0] <= c.away_s]
        if len(a) < 3 or a[-1][0] - a[0][0] < 0.2 or now - a[-1][0] > 0.4:
            return False
        gap, w = [x[1] for x in a], [x[2][2] - x[2][0] for x in a]
        return (gap[-1] >= c.min_gap_m and gap[-1] - gap[0] >= c.away_gain_m and gap[-1] >= max(gap) - 0.5
                and w[-1] <= (1.0 - c.away_shrink) * w[0] and w[-1] <= 1.03 * min(w))

    def room(self, v: float, lead_v: float, head_s: float) -> float:
        """Distance needed behind a moving car: 4 m, head_s of driving, and what it takes to lose the speed difference (0.8 s until
        we brake, then 4 m/s²). 140 recorded full brakes above 29 km/h, simulated without them and with the car ahead moving as
        recorded: 16 were not needed, 7 came later, in none did we get closer to the car ahead than 3 m because of it."""
        rel = max(0.0, v - lead_v)
        return self.cfg.min_gap_m + head_s * v + 0.8 * rel + rel * rel / 8.0

    def closing(self, now: float) -> bool:
        """Our own box of the nearest obstacle grows fast: there in less than follow_ttc_s."""
        a = [x for x in self._track if now - x[0] <= 0.7 + self.cfg.max_age_s]
        a = [x for x in a if a[-1][0] - x[0] <= 0.7]
        if len(a) < 3 or a[-1][0] - a[0][0] < 0.25:
            return False  # not seen for long enough: openpilot's own estimate decides
        t = np.array([x[0] - a[0][0] for x in a])
        w = np.log([max(1e-4, x[2][2] - x[2][0]) for x in a])  # fractions of the picture
        return float(np.polyfit(t, w, 1)[0]) >= 1.0 / self.cfg.follow_ttc_s

    def stuck_side(self, now: float) -> float | None:
        """Which way to go around when stuck (StuckRecovery's side_hint): the
        recent close obstacle was to the right → +1 (go left), to the left → −1."""
        c = self.cfg
        if self.near_obs is None or now - self.near_obs[0] > c.side_memo_s:
            return None
        lat = self.near_obs[1].lat_m
        return None if abs(lat) < c.side_min_lat_m else (1.0 if lat > 0 else -1.0)

    def update(self, now: float, v: float, op_lead_m: float | None = None, op_lead_v: float | None = None,
               op_lead_prob: float = 0.0) -> str:
        """openpilot's lead (radarState.leadOne): distance (None if none), speed, and how sure the model is of it."""
        c = self.cfg
        o = self.obs if now - self.obs_t <= c.max_age_s else None
        v = max(0.0, v)
        away = self.pulling_away(now)
        if away:
            self._until["brake"] = self.near_t = -1e9
        if o is not None:
            same = op_lead_m is not None and abs(op_lead_m - o.gap_m) <= max(c.confirm_tol_m, 0.4 * o.gap_m)
            closing = self.closing(now)
            confirmed = v < c.confirm_v or o.gap_m < c.confirm_free_m or same or closing
            need_p = c.follow_prob_steady if op_lead_v is not None and op_lead_v >= v - c.follow_steady_dv else c.follow_prob
            follows = (same and op_lead_v is not None and op_lead_prob >= need_p and v >= c.confirm_v and o.name in VEHICLES
                       and not closing)
            if o.gap_m < max(c.min_gap_m, v * c.ttc_brake_s) and confirmed and not away \
                    and not (follows and o.gap_m >= self.room(v, op_lead_v, c.follow_brake_s)):
                self._until["brake"] = now + c.hold_s
            if o.gap_m < max(c.cut_gap_m, v * c.ttc_cut_s) \
                    and not (follows and o.gap_m >= self.room(v, op_lead_v, c.follow_cut_s)):
                self._until["cut"] = now + c.hold_s
            if o.gap_m < c.near_m and not away:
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
class SameObstacle:
    """Is what holds us still the same thing as when the wait began? Cars passing by one after another are not a parked obstacle.

    2026-12-19 (D31): waiting to merge, the 15 s for "parked obstacle" ran on while the cars in front changed, and the car reversed
    into the traffic. 98 recorded waits: a parked obstacle moves less than 1 m in the readings (68), traffic more than 3 m (24)."""

    gap_m: float = 2.0
    lat_m: float = 1.0
    for_s: float = 0.5  # a different reading must last this long (detections flicker)
    ref: tuple[float, float] | None = None
    off_t: float | None = None

    def start(self) -> None:
        self.ref = self.off_t = None

    def changed(self, now: float, gap: float | None, lat: float | None) -> bool:
        """Call every step with the current reading (None = nothing seen right now); True = something else is in front now."""
        if gap is None:
            return False
        cur = (gap, lat or 0.0)
        if self.ref is None:
            self.ref = cur
        if abs(cur[0] - self.ref[0]) <= self.gap_m and abs(cur[1] - self.ref[1]) <= self.lat_m:
            self.off_t = None
            return False
        self.off_t = now if self.off_t is None else self.off_t
        if now - self.off_t < self.for_s:
            return False
        self.ref, self.off_t = cur, None
        return True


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
