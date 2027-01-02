#!/usr/bin/env python3
"""Find our own car in the chase-camera frame (YOLO) → the virtual camera's ego occlusion box.

GTA6 sets the chase camera's height and distance per vehicle model, and body sizes differ: a fixed 3D box
(VirtualCamera.EGO_BOXES) misses the roof of tall vehicles (vans, trucks) → the roof is projected as a big "obstacle" on the
road ahead; for low cars it masks too much → the real road 7–18 m ahead of the bumper (and the lower half of a close
lead car) is replaced by older frames.
Our own car = the big car that is always at the bottom centre of the frame: take quantiles of the last few seconds of
detection boxes, plus a small margin.
Sample only while driving forward (> 2 m/s): when stopped the camera may swing in front of the car (wrong box), and
during an R3 reverse the camera faces backwards, so that doesn't count either.

  python -m opbridge.egocar logs/opbridge_XXXX [...]   # run over a recording and print the box measured for each car
"""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

Rect = tuple[float, float, float, float]  # normalized (x0, y0, x1, y1)
VEHICLES = ("car", "truck", "bus")


@dataclass
class EgoFinderConfig:
    window: int = 12  # detection boxes kept (one every 0.5 s ≈ 6 s: catches up within seconds after a car change)
    min_n: int = 4  # at least this many consistent boxes before giving an answer
    max_age_s: float = 20.0
    conf: float = 0.25
    cx_tol: float = 0.12  # max distance of the box centre from the frame's centre line (the camera swings a bit in turns)
    # box bottom must reach at least this far down the frame (lead and oncoming car boxes end near the horizon)
    bottom_min: float = 0.68
    width_range: tuple[float, float] = (0.07, 0.45)
    cut_off: float = 0.985  # box bottom below this line = cut off by the lower edge of the picture
    top_min: float = 0.30  # box top never above this (the horizon is near 0.29; higher means it merged with something else)
    agree_iou: float = 0.5  # IoU with the median box below this is an outlier (e.g. merged with a car in the next lane)
    q_lo: float = 0.2  # quantile for the outer edges (conservative: must also cover boxes while the camera swings in turns)
    margin_x: float = 0.02  # extra outer margin (mirrors, antennas, detection error)
    margin_top: float = 0.03
    margin_bottom: float = 0.02
    roof: bool = True  # measure the real top of our car (RoofEdge) instead of the fixed margin_top
    roof_margin: float = 0.008  # above the measured roof (RoofEdge); margin_top only until it is measured
    change_min: float = 0.008  # rebuild the virtual camera tables only when an edge moves more than this
    v_min: float = 2.0  # sample only while driving forward (m/s)
    # The same car in the same chase camera keeps its size: a much lower box inside the known one is only a part of it.
    # 2026-12-19 (D30, dark pickup at night): YOLO saw only the cab, the box shrank to it for 68 s; the uncovered tailgate stayed
    # in openpilot's picture and the emergency brake hit at 37 km/h for our own roof
    part_h: float = 0.67  # box height / known height; parts 0.5-0.6, whole cars 0.74 and up (zoom with speed)
    part_max_n: int = 60  # this many parts in a row (about 30 s of driving) -> it is a smaller car after all, measure again
    # Before it is measured nothing says how high our car is, but a whole one was never lower than 0.24 of the picture and its roof never
    # below 0.61 (501 recorded drives). 2026-12-30 (D415): on an unlit road the pickup's cab alone (0.17 high) was measured as the car.
    # openpilot saw its tailgate on the road, the emergency brake hit at 41 km/h for the cab, and the shape matched another car's steering
    whole_h_min: float = 0.214
    whole_top_max: float = 0.63


def only_part(r: Rect, cfg: EgoFinderConfig) -> bool:
    """Too low for a whole car in the chase camera: only its cab or only its tailgate was seen."""
    return r[3] - r[1] < cfg.whole_h_min or r[1] > cfg.whole_top_max


def iou(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_ego(dets, w: int, h: int, cfg: EgoFinderConfig) -> Rect | None:
    """The box in the detections that most looks like our own car (normalized); None if none.

    The biggest one, but a box cut off by the lower edge of the picture only when there is nothing else: that is a car
    right behind us, between the camera and our car. Taken as ours, our real car became an obstacle 0-3 m ahead."""
    best: Rect | None = None
    best_key = (False, 0.0)
    for d in dets:
        if d.name not in VEHICLES or d.conf < cfg.conf:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        r = (x0 / w, y0 / h, x1 / w, y1 / h)
        bw = r[2] - r[0]
        if abs(0.5 * (r[0] + r[2]) - 0.5) > cfg.cx_tol or r[3] < cfg.bottom_min or r[1] < cfg.top_min:
            continue
        if not cfg.width_range[0] <= bw <= cfg.width_range[1]:
            continue
        key = (r[3] < cfg.cut_off, bw * (r[3] - r[1]))
        if best is None or key > best_key:
            best, best_key = r, key
    return best


def _riding(persons: list, bikes: list) -> bool:
    """Riding a motorbike / bicycle: directly below the person is a two-wheeler that overlaps them horizontally with its
    bottom below their feet (2026-11-22 on the sea bridge: riding a motorbike was taken for walking; the motorbike box
    is only 6% of the frame width, too small to count as a "car").
    persons: (feet y1, x0, x1); bikes: (x0, y0, x1, y1), all normalized."""
    for py1, px0, px1 in persons:
        for bx0, by0, bx1, by1 in bikes:
            overlap = min(px1, bx1) - max(px0, bx0)
            if overlap > 0.5 * min(px1 - px0, bx1 - bx0) and by1 >= py1 - 0.02 and by0 < py1:
                return True
    return False


def riding(dets, w: int, h: int) -> bool:
    """The player is riding a motorbike / bicycle (a person at the frame centre + a two-wheeler directly below). A motorbike
    is too narrow for pick_ego to find "our own car", so run.py
    relies on this to switch from on foot back to in a vehicle."""
    persons, bikes = [], []
    for d in dets:
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
        if d.name == "person" and 0.25 < cx < 0.78 and 0.35 < cy < 0.95 and (y1 - y0) / h > 0.2 and d.conf > 0.5:
            persons.append((y1 / h, x0 / w, x1 / w))
        if d.name in ("motorcycle", "bicycle") and d.conf > 0.3:
            bikes.append((x0 / w, y0 / h, x1 / w, y1 / h))
    return _riding(persons, bikes)


def near_traffic(dets, w: int, h: int, ego: Rect | None = None, conf: float = 0.35) -> int:
    """Number of cars near us in the chase camera, excluding our own (box wider than 12% of the frame or bottom below 62%,
    roughly within 15 m). Use: make sure nothing is alongside before a K-turn (2026-11-22 round 93: queued on a suspension
    bridge, navigation rerouted and the route ended up behind the car → K-turn in traffic, reversed into the van alongside,
    and its driver got out, dragged the protagonist out and beat them up)."""
    n = 0
    for d in dets:
        if d.name not in VEHICLES or d.conf < conf:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        r = (x0 / w, y0 / h, x1 / w, y1 / h)
        if ego is not None and iou(r, ego) > 0.4:
            continue
        if r[2] - r[0] > 0.12 or r[3] > 0.62:
            n += 1
    return n


def behind_windscreen(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> bool:
    """A person box (pixels) shaped like someone sitting in our own car, seen from the front: head and shoulders only, at the
    bottom of the frame. Measured 2026-12-19: driver and passenger h/w 1.16 and 0.94, 0.28-0.30 of the frame high, bottom at
    0.98. The player really outside during a recovery (4 recordings): standing h/w 2.0-3.3, knocked down 0.43."""
    ratio = (y1 - y0) / max(1.0, x1 - x0)
    return 0.8 <= ratio <= 1.35 and (y1 - y0) / h < 0.36 and y1 / h > 0.93


def own_car_in_place(dets, w: int, h: int, own: Rect | None, min_iou: float = 0.4) -> bool:
    """A vehicle is where our own car was measured while driving (own, normalized). Measured over all recorded "on foot"
    hits (2026-12-20): player really outside: overlap at most 0.24 (the camera follows the player, the car is elsewhere in
    the picture); player in the car with people beside it: 0.52-0.88."""
    if own is None:
        return False
    for d in dets:
        if d.name in VEHICLES:
            x0, y0, x1, y1 = (float(v) for v in d.xyxy)
            if iou((x0 / w, y0 / h, x1 / w, y1 / h), own) >= min_iou:
                return True
    return False


def on_foot(dets, w: int, h: int, looking_back: bool = False, own: Rect | None = None) -> bool:
    """In the chase camera the player is at the frame centre: a large "person" in the middle and no big car covering the
    centre → the player is out of the vehicle (on foot).
    (Same as tools/get_car.py; measured 2026-11-20: after the original owner took the car back, run.py kept sending steering
    and pressing R3 (= crouch while on foot).)
    A person standing in front of a car (feet closer to the camera than the car's bottom) also counts as on foot: spawn
    points often have a parked car (2026-11-21 round 77: respawned after death in front of a big truck, with both a
    person and a car in the middle → kept treating it as in a vehicle). On foot the camera puts the person centre-right
    (cx up to 0.75), so the range is wider.
    The "person" visible while in a vehicle is the driver in the rear window: inside our car box, feet (box bottom)
    above the car's bottom.
    looking_back: the camera faces the front of our car (reverse recovery holds R3): YOLO often misses the car body there and
    only sees the people behind the windscreen. Taken as on foot, nothing was sent any more and the camera stayed turned
    around for good (2026-12-19, stuck under an overpass).
    own: where our car was measured while driving. As long as a car is there we are in it, whoever walks past beside it: a
    pedestrian on the sidewalk with feet below our bumper in the picture ended a good drive (2026-12-20, D71)."""
    if own_car_in_place(dets, w, h, own):
        return False
    persons, cars, bikes = [], [], []
    for d in dets:
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
        if d.name == "person" and 0.25 < cx < 0.78 and 0.35 < cy < 0.95 and (y1 - y0) / h > 0.25 and d.conf > 0.5:
            if looking_back and behind_windscreen(x0, y0, x1, y1, w, h):
                continue
            persons.append((y1 / h, x0 / w, x1 / w))
        if d.name in VEHICLES and 0.3 < cx < 0.7 and 0.35 < cy < 0.95 and (x1 - x0) / w > 0.2:
            cars.append(y1 / h)
        if d.name in ("motorcycle", "bicycle") and d.conf > 0.3:
            bikes.append((x0 / w, y0 / h, x1 / w, y1 / h))
    if not persons:
        return False
    if _riding(persons, bikes):
        return False
    if not cars:
        return True
    # the person's feet are closer to the camera than the car's bottom: person in front of the car
    return max(p[0] for p in persons) > max(cars) + 0.03


def door_threat(dets, w: int, h: int, ego: Rect, conf: float = 0.45) -> bool:
    """Someone is right at our car's door (chase camera): GTA pedestrians
    and robbed owners open the door and drag the protagonist out.

    Looks at "person" boxes: centre within the door band at the left/right edge of the ego box (35% of the box width outside
    to 30% inside), feet between the lower half of the body and the car's bottom (standing on the ground beside the car; the
    driver in the rear window is at the box centre with feet above the car's bottom), box height at least 35% of the car box
    (crouching at the door counts, distant pedestrians don't).
    2026-11-27 evening, rounds 61 and 63: while stopped waiting for openpilot to engage, the original owner / a pedestrian
    opened the driver-side door and the protagonist was dragged out and killed, or the car was driven away."""
    ex0, ey0, ex1, ey1 = ego
    ew, eh = ex1 - ex0, ey1 - ey0
    if ew <= 0 or eh <= 0:
        return False
    zones = ((ex0 - 0.35 * ew, ex0 + 0.30 * ew), (ex1 - 0.30 * ew, ex1 + 0.35 * ew))
    bikes = [tuple(float(v) for v in d.xyxy) for d in dets if d.name in ("motorcycle", "bicycle") and d.conf >= 0.3]
    for d in dets:
        if d.name != "person" or d.conf < conf:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        # A person on a motorbike / bicycle (waiting in traffic beside the driver's seat) isn't carjacking: 2026-11-28
        # round 75, downtown, a motorbike rider beside the pickup
        # triggered twice → charged into the armoured truck ahead
        if any(min(x1, bx1) - max(x0, bx0) > 0.5 * (bx1 - bx0) and by0 < y1 and by1 > 0.5 * (y0 + y1)
               for bx0, by0, bx1, by1 in bikes):
            continue
        x0, x1, y0, y1 = x0 / w, x1 / w, y0 / h, y1 / h
        cx = 0.5 * (x0 + x1)
        if (y1 - y0) < 0.35 * eh or not (ey0 + 0.4 * eh <= y1 <= ey1 + 0.05):
            continue
        ix = max(0.0, min(x1, ex1) - max(x0, ex0))
        iy = max(0.0, min(y1, ey1) - max(y0, ey0))
        if ix * iy > 0.75 * (x1 - x0) * (y1 - y0):
            continue  # mostly inside our own car box: driver or passengers behind the windows
        if any(lo <= cx <= hi for lo, hi in zones):
            return True
    return False


def police_lights(bgr: np.ndarray, box: tuple[float, float, float, float], min_px: int = 20) -> bool:
    """Saturated bright blue near the roof (box top −10% to +30%) = emergency lights.
    Blue only: red and blue flash alternately, so a single frame often shows only one colour; red gets confused with
    taillights (40 false hits in the saved frames).
    Err on the side of rejecting: bright blue paint sometimes matches too (2 of 1,656 boxes in the saved frames), which only
    means picking another car; missing a police car = getting arrested.
    2026-11-22 at night: get_car walked up to a police car with its lights on and pulled the door → two stars → arrested."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = box
    bh = y1 - y0
    top = bgr[max(0, int((y0 - 0.1 * bh) * h)):max(0, int((y0 + 0.3 * bh) * h)),
              max(0, int(x0 * w)):min(w, int(x1 * w))].astype(np.int16)
    if top.size == 0:
        return False
    b, g, r = top[..., 0], top[..., 1], top[..., 2]
    return int(((b > 200) & (r < 110) & (g < 170) & (b - r > 110)).sum()) >= min_px


class RoofEdge:
    """The highest part of our own car in the chase picture (roof, roof lights, racks): `top` as a fraction of the picture
    height, None until measured.

    While we drive straight the road moves and our own car stays still: edges that are at the same place in the last pictures
    belong to the car. They are followed upwards from the roof YOLO sees, so a car ahead at a constant distance is not taken
    for ours. Eight recordings (small car and pickup, day and night): nothing at all above the car, 16-67 still pixels in its
    first rows; the pickup's roof lights stand 0.011-0.019 above the YOLO box, the small car's roof is where the box says."""

    X0, X1, Y0, Y1 = 0.34375, 0.65625, 0.39815, 0.66667  # part of the picture looked at (half size: 300 x 145)
    KEEP = 20  # pictures (two a second)
    MIN_N = 16
    EVERY = 4  # measure again after this many new ones
    MIDDLE = 0.6  # share of the box width looked at: lane lines beside the car can stand still too
    EDGE = 7.5  # brightness steps per pixel: our own headlight glow on the road stands still too (95 % below 6.2, roof lights 95 % above 8.9)
    MIN_PX = 6  # still pixels in a row
    GAP = 2  # rows without enough of them before the car has ended
    UP_MAX = 0.06  # never further above the box than this

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.pics: deque[np.ndarray] = deque(maxlen=self.KEEP)
        self.tops: deque[float] = deque(maxlen=6)
        self.n_new = 0
        self.top: float | None = None

    def add(self, luma: np.ndarray, box: Rect) -> None:
        """luma: the whole chase picture; box: our car without margin. Call only while driving straight."""
        import cv2

        h, w = luma.shape[:2]
        a = luma[int(self.Y0 * h):int(self.Y1 * h), int(self.X0 * w):int(self.X1 * w)]
        self.pics.append(cv2.resize(a, (300, 145), interpolation=cv2.INTER_AREA))
        self.n_new += 1
        if len(self.pics) >= self.MIN_N and self.n_new >= self.EVERY:
            self.n_new = 0
            t = self._measure(box)
            if t is not None:
                self.note(t)

    def note(self, top: float) -> None:
        self.tops.append(top)
        self.top = float(np.median(self.tops))  # the camera's small zoom with speed (0.002) is inside roof_margin

    def _measure(self, box: Rect) -> float | None:
        import cv2

        a = np.array(self.pics, np.float32)
        med = np.median(a, axis=0)
        moving = cv2.blur(np.median(np.abs(a - med), axis=0), (3, 3))
        edge = np.hypot(cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        cx, half = 0.5 * (box[0] + box[2]), 0.5 * self.MIDDLE * (box[2] - box[0])
        c0, c1 = (int((x - self.X0) / (self.X1 - self.X0) * 300) for x in (cx - half, cx + half))
        still = (edge > self.EDGE) & (edge > 0.8 * moving)
        ry = (self.Y1 - self.Y0) / 145
        roof = int((box[1] - self.Y0) / ry)
        start, end = roof + 4, max(0, int((box[1] - self.UP_MAX - self.Y0) / ry))  # just below the roof of the box ... highest
        if not end + 2 < roof or start >= 145:
            return None
        # A solid lane line beside a car that keeps its place in the lane stands still too, but it goes on upwards out of the
        # part looked at; roof lights end
        above = still[end:roof - 1]
        _, lab = cv2.connectedComponents(above.astype(np.uint8), connectivity=8)
        above &= ~np.isin(lab, np.unique(lab[:2][above[:2]]))
        rows = still[:, max(0, c0):c1].sum(axis=1) >= self.MIN_PX
        found, gap = None, 0
        for r in range(start, end - 1, -1):
            if rows[r]:
                found, gap = r, 0
            else:
                gap += 1
                if gap > (self.GAP if found is not None else 8):
                    break
        return None if found is None else self.Y0 + found * ry


class EgoCarFinder:
    def __init__(self, cfg: EgoFinderConfig | None = None, detector=None) -> None:
        self.cfg = cfg or EgoFinderConfig()
        self._det = detector
        self.boxes: deque[tuple[float, Rect]] = deque(maxlen=self.cfg.window)
        self.n_seen = 0
        self.n_miss = 0
        self.whole: Rect | None = None  # this car's measured box, without margin
        self.n_part = 0  # parts of it seen in a row
        self.low = False  # nothing but "parts" for part_max_n: it really is that low
        self.roof = RoofEdge()
        self.margin_top = self.cfg.margin_top  # top margin in the last estimate

    def reset(self) -> None:
        """Another car: measure from the beginning."""
        self.boxes.clear()
        self.roof.reset()
        self.whole, self.n_part, self.low = None, 0, False

    def is_part(self, r: Rect) -> bool:
        """Only a part of our own car (cab, tailgate), not the whole one."""
        w, m = self.whole, self.cfg.margin_x
        if w is None:
            return not self.low and only_part(r, self.cfg)
        return r[3] - r[1] < self.cfg.part_h * (w[3] - w[1]) and r[0] > w[0] - m and r[2] < w[2] + m

    @property
    def detector(self):
        if self._det is None:
            from opgta6.vision.detector import ObjectDetector

            self._det = ObjectDetector(conf=min(0.3, self.cfg.conf))
        return self._det

    def observe(self, t: float, bgr: np.ndarray) -> Rect | None:
        h, w = bgr.shape[:2]
        r = pick_ego(self.detector.detect(bgr), w, h, self.cfg)
        self.add(t, r)
        return r

    def add(self, t: float, r: Rect | None) -> None:
        if r is None:
            self.n_miss += 1
            return
        if self.is_part(r):
            self.n_part += 1
            self.n_miss += 1
            if self.n_part < self.cfg.part_max_n:
                return
            self.reset()
            self.low = True
        self.n_part = 0
        self.n_seen += 1
        self.boxes.append((t, r))

    def estimate(self, now: float) -> Rect | None:
        """Recent boxes → occlusion box (with margin); None if too few or inconsistent (keep the current occlusion)."""
        c = self.cfg
        rs = [r for t, r in self.boxes if now - t <= c.max_age_s]
        if len(rs) < c.min_n:
            return None
        a = np.array(rs)
        med = tuple(float(x) for x in np.median(a, axis=0))
        keep = np.array([iou(r, med) >= c.agree_iou for r in rs])
        if keep.sum() < c.min_n:
            return None
        a = a[keep]
        x0, y0 = (float(np.quantile(a[:, i], c.q_lo)) for i in (0, 1))
        x1, y1 = (float(np.quantile(a[:, i], 1.0 - c.q_lo)) for i in (2, 3))
        self.whole = (x0, y0, x1, y1)
        self.margin_top = c.margin_top if self.roof.top is None or not c.roof else y0 - self.roof.top + c.roof_margin
        return (max(0.0, x0 - c.margin_x), max(0.0, y0 - self.margin_top), min(1.0, x1 + c.margin_x),
                min(1.0, y1 + c.margin_bottom))

    def changed(self, new: Rect | None, cur: Rect | None) -> bool:
        if new is None:
            return False
        if cur is None:
            return True
        return max(abs(a - b) for a, b in zip(new, cur)) > self.cfg.change_min


class StartPlace:
    """Where our car stands in the picture before it has been measured while driving: ONLY for the on-foot check (not the
    occlusion mask). D91, D129, D205 (2026-12-23): a person at our car before it first drove (a blocked driver walking to
    our door) was taken for the player on foot, because there was no measured place to compare with; the leg ended
    although Jason sat in the car. A fixed default place was rejected (it hid 5 real on-foot cases: Jason walking behind
    a parked car), so this one is measured per leg, and only from pictures that do not look on foot themselves: a start
    on foot behind a parked car measures nothing.
    Replay (scratch/op10/foot_start.py): of 6 recorded on-foot hits before the car was measured, only D205 (false) had a
    start place, and it is suppressed; really on foot, a vehicle overlaps our measured place by at most 0.24
    (scratch/op10/foot_iou.py), the check needs 0.4."""

    every_s: float = 0.5  # one box per half second (as the driving measurement)

    def __init__(self, cfg: EgoFinderConfig | None = None) -> None:
        self.finder = EgoCarFinder(cfg)
        self.place: Rect | None = None
        self._t = -1e9

    def reset(self) -> None:
        self.finder.reset()
        self.place, self._t = None, -1e9

    def add(self, t: float, ego: Rect | None, looks_on_foot: bool) -> None:
        if ego is None or looks_on_foot or t - self._t < self.every_s:
            return
        self._t = t
        self.finder.add(t, ego)
        est = self.finder.estimate(t)
        if est is not None:
            self.place = est


def car_box(mask: Rect, top: float, cfg: EgoFinderConfig) -> Rect:
    """Our own car inside the occlusion mask (EgoCarFinder.estimate), without the margins around it. top: the mask's top margin above
    the box YOLO draws. Once the roof is measured the car ends there, not at that box: 2027-01-02 (D437, D421) the box ended at the
    pickup's roll bar, and the cab above it was "a car 0 m ahead". Replay of 63 drives: 7 brakes for our own cab before, 0 after."""
    if top != cfg.margin_top:
        top = min(top, cfg.roof_margin)
    return (mask[0] + cfg.margin_x, mask[1] + top, mask[2] - cfg.margin_x, mask[3] - cfg.margin_bottom)


def fmt(r: Rect | None) -> str:
    return "boxes" if r is None else f"x {r[0]:.3f}-{r[2]:.3f} y {r[1]:.3f}-{r[3]:.3f}"


def main(argv: list[str]) -> None:
    import cv2

    finder = EgoCarFinder()
    for d in argv:
        p = Path(d)
        f = next((p / n for n in ("frames.mp4", "frames.mkv") if (p / n).exists()), None)
        if f is None:
            print(f"{d}: no frames.mp4/mkv")
            continue
        finder.boxes.clear()
        finder.n_seen = finder.n_miss = 0
        import json

        meta = [json.loads(line) for line in open(p / "frames.jsonl")] if (p / "frames.jsonl").exists() else []
        cap = cv2.VideoCapture(str(f))
        i, rect = 0, None
        while True:
            ok = cap.grab()
            if not ok:
                break
            v = (meta[i].get("v") if i < len(meta) else None) if meta else finder.cfg.v_min
            if i % 10 == 0 and v is not None and v >= finder.cfg.v_min:  # 20 fps → every 0.5 s (same as run.py)
                ok, bgr = cap.retrieve()
                if ok:
                    finder.observe(i / 20.0, bgr)
                    rect = finder.estimate(i / 20.0) or rect
            i += 1
        print(f"{p.name}: frames {i}, ego seen {finder.n_seen}/{finder.n_seen + finder.n_miss} -> {fmt(rect)}")


if __name__ == "__main__":
    main(sys.argv[1:])
