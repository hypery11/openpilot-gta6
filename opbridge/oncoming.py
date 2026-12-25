"""Wrong carriageway, seen from the traffic: where people drive on the right, oncoming vehicles pass on our left. Vehicles that
come towards us and pass on our RIGHT mean that we are on the wrong side.

2026-12-19 (D15): the car rolled over the median before openpilot took over, then drove 90 s against the traffic, up a ramp and
onto a motorway. The other two checks had nothing to look at: no yellow line close on our right (opbridge/wrongway.py), and no
GPS line in the minimap (RouteSide), which lay behind us or outside the picture.

Works on the YOLO boxes of the chase picture that the AEB uses anyway. Pure Python, no extra model.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

# typical width (m) seen from the front: second way to measure the distance, see _passing()
VEHICLES = {"car": 1.9, "truck": 2.3, "bus": 2.5, "motorcycle": 0.8}


@dataclass
class OncomingConfig:
    min_conf: float = 0.4
    far_m: float = 45.0  # boxes further away are too coarse (1 px ≈ 1 m)
    near_m: float = 14.0  # side (left/right) is judged only this close: further away a bend puts oncoming cars on either side
    side_m: float = 2.0  # at least this far beside our middle …
    side_max_m: float = 9.0  # … and at most: further right may be a frontage road with its own two directions
    min_speed: float = 5.0  # m/s over ground towards us: parked and crawling cars do not count
    min_ratio: float = 2.0  # closing speed / our own speed: our speed may be read too low, then parked cars "come" at us
    min_s: float = 0.45  # seen for at least this long
    from_m: float = 20.0  # first seen at least this far ahead: a box that jitters on a parked car never was
    max_drift: float = 0.2  # sideways / closing speed: cars crossing or turning at a junction do not count
    min_hits: int = 4
    max_gap_s: float = 0.45  # a track without a box for this long is over
    window_s: float = 25.0  # vehicles passing within this time are counted together
    need: int = 2  # this many on the right with none on the left, or …
    need_mixed: int = 3  # … this many, and more than on the left (in the middle of the oncoming lanes they pass on both sides)
    hold_s: float = 30.0  # nothing has come towards us on the right for this long: start over
    clear_left: int = 2  # this many on the left with none on the right since: we are on the right side again
    # Traffic going OUR way on our left or in our lane (2026-12-25, D365): on the wrong side of the road everything there comes
    # towards us. Night motorway work zone: the white right edge line under sodium lamps was read as yellow twice; the plain
    # wrong-side rule disengaged and steered right onto the shoulder into the barrels (reversed out, later stood still in the
    # lane). Census of 39 live latches (scratch/op10/ww_sameway.py): such a vehicle in the 10 s before 7 false latches, in the
    # 15 s after 3 more; 0 of 8 real ones (before or after), 0 in the 2 real wrong-carriageway episodes of D15 (+-20 s).
    same_min_u: float = 4.0  # its speed over ground in our direction (m/s) at least this …
    same_ratio: float = 0.5  # … and at least this share of ours: our speed read up to 2x too high does not make parked cars move
    same_window_s: float = 1.5  # rates over this much of the track …
    same_span_s: float = 1.0  # … covering at least this long …
    same_hits: int = 6  # … with at least this many boxes
    same_min_ahead_m: float = 6.0  # nearer boxes are too coarse (and our own car sits at about -2 m)
    same_left_m: float = 9.0  # at most this far to our left: further out may be a frontage road with its own two directions
    same_right_m: float = 0.5  # at most this far to our right: the correct lanes beside the yellow line start ~2 m out
    same_max_across: float = 1.0  # m/s sideways: cars crossing at a junction do not count
    same_max_ahead_m: float = 30.0  # further out a bend or our own angle to the road moves the correct lanes into "our lane"
    same_max_curv: float = 0.02  # 1/m: not judged in tighter turns (12-19 06:55: during a U-turn a turning car looked same-way)
    same_bend_cap_m: float = 3.0  # sideways places are taken relative to the planned path (0.5 * curv * ahead^2), at most this much
    same_hold_s: float = 10.0  # the plain wrong-side rule does not latch this long after such a vehicle


@dataclass
class _Track:
    pts: list = field(default_factory=list)  # (t, ahead m, right m, own speed, distance from the box width m, right of the path m)
    counted: bool = False


class OncomingSide:
    """update() once per detection frame; `wrong` is True while the traffic says that we are on the wrong side."""

    def __init__(self, cfg: OncomingConfig | None = None) -> None:
        self.cfg = cfg or OncomingConfig()
        self.tracks: list[_Track] = []
        self.passed: deque[tuple[float, str]] = deque(maxlen=40)
        self.wrong = False
        self.last_right = -1e9  # last time a vehicle passed on the right
        self.last_same = -1e9  # last time a vehicle went our way on our left or in our lane (see same_min_u)
        self.same_info: tuple | None = None  # (ahead m, right m, its speed m/s, our speed m/s) of that vehicle

    def reset(self) -> None:
        self.tracks.clear()
        self.passed.clear()
        self.wrong = False

    def count(self, now: float, side: str) -> int:
        return sum(1 for t, s in self.passed if s == side and now - t <= self.cfg.window_s)

    def update(self, now: float, dets, v: float, *, focal_w: float, aspect: float, height_m: float, pitch_deg: float, cam_x: float,
               passing: bool = True, curv: float = 0.0) -> bool:
        """dets: (name, confidence, (x0, y0, x1, y1)) with coordinates 0..1; focal_w: focal length / picture width; aspect: width /
        height; cam_x: camera position relative to the car (m, behind = negative). passing=False: only track and watch for traffic
        going our way (last_same); vehicles passing us are not counted and the verdict stays as it is. curv: curvature of the
        planned path (1/m, right positive), for the same-way test only."""
        c = self.cfg
        seen = []
        for name, conf, (x0, _y0, x1, y1) in dets:
            if name not in VEHICLES or conf < c.min_conf or y1 > 0.985:
                continue
            ang = math.radians(pitch_deg) + math.atan2((y1 - 0.5) / aspect, focal_w)
            if ang <= math.radians(1.0):
                continue
            d = height_m / math.tan(ang)
            ahead = d + cam_x
            if -4.0 < ahead < c.far_m:
                right = d * ((x0 + x1) / 2 - 0.5) / focal_w
                bend = max(-c.same_bend_cap_m, min(c.same_bend_cap_m, 0.5 * curv * ahead * max(ahead, 0.0)))
                seen.append((ahead, right, VEHICLES[name] * focal_w / max(x1 - x0, 1e-3),
                             None if abs(curv) > c.same_max_curv else right - bend))
        self.tracks = [k for k in self.tracks if now - k.pts[-1][0] <= c.max_gap_s]
        free = list(range(len(seen)))
        for k in self.tracks:
            t, a, r = k.pts[-1][:3]
            dt = now - t
            if len(k.pts) >= 2 and k.pts[-1][0] > k.pts[-2][0]:
                rate = (a - k.pts[-2][1]) / (t - k.pts[-2][0])
                a += max(-60.0, min(5.0, rate)) * dt
            best = min(free, key=lambda i: abs(seen[i][0] - a) + 2.0 * abs(seen[i][1] - r), default=None)
            if best is not None and abs(seen[best][0] - a) < 2.5 + 0.12 * abs(a) + 6.0 * dt and abs(seen[best][1] - r) < 1.8:
                k.pts.append((now, seen[best][0], seen[best][1], v, seen[best][2], seen[best][3]))
                free.remove(best)
        self.tracks += [_Track([(now, seen[i][0], seen[i][1], v, seen[i][2], seen[i][3])]) for i in free]
        for k in self.tracks:
            same = self._same_way(k, now)
            if same is not None:
                self.last_same, self.same_info = now, same
        if not passing:
            return self.wrong
        for k in self.tracks:
            side = self._passing(k)
            if side:
                k.counted = True
                self.passed.append((now, side))
                if side == "right":
                    self.last_right = now
        right, left = self.count(now, "right"), self.count(now, "left")
        if not self.wrong:
            self.wrong = right >= c.need if not left else right >= c.need_mixed and right >= left
        else:
            last = [s for _, s in self.passed][-c.clear_left:]
            if len(last) == c.clear_left and all(s == "left" for s in last):
                self.wrong = False
                self.passed.clear()
        return self.wrong

    def _same_way(self, k: _Track, now: float) -> tuple | None:
        """(ahead, right, its speed, our speed) when this vehicle ahead goes our way on our left or in our lane, else None."""
        c = self.cfg
        p = [q for q in k.pts if now - q[0] <= c.same_window_s]
        if len(p) < c.same_hits or p[-1][0] - p[0][0] < c.same_span_s or min(q[1] for q in p) < c.same_min_ahead_m:
            return None
        if p[-1][1] > c.same_max_ahead_m or any(q[5] is None for q in p[-3:]):
            return None
        dt = p[-1][0] - p[0][0]
        own = sum(q[3] for q in p) / len(p)
        # closing speed by ground position and by box width: the larger one, so the vehicle's own speed comes out the smaller
        closing = max(p[0][1] - p[-1][1], p[0][4] - p[-1][4]) / dt
        u = own - closing
        r = sum(q[5] for q in p[-3:]) / len(p[-3:])  # relative to the planned path
        if u < max(c.same_min_u, c.same_ratio * own) or abs(p[-1][2] - p[0][2]) / dt > c.same_max_across:
            return None
        if not -c.same_left_m <= r <= c.same_right_m:
            return None
        return (round(p[-1][1], 1), round(r, 1), round(u, 1), round(own, 1))

    def _passing(self, k: _Track) -> str:
        """"right"/"left" once this vehicle, coming towards us, is beside or close in front of us; "" otherwise."""
        c = self.cfg
        if k.counted or len(k.pts) < c.min_hits or k.pts[-1][1] > c.near_m:
            return ""
        t1, a1, r1 = k.pts[-1][:3]
        p = [q for q in k.pts if t1 - q[0] <= 1.2]
        t0, a0, r0 = p[0][:3]
        if t1 - t0 < c.min_s or len(p) < c.min_hits:
            return ""
        own = sum(q[3] for q in p) / len(p)
        # The ground distance is up to twice too long uphill or while the car dips under braking; then a queue at a red light
        # "comes" at us (2026-11-30). The box width does not depend on the slope, so both have to say that it is coming
        closing = min(a0 - a1, p[0][4] - p[-1][4]) / (t1 - t0)
        across = abs(r1 - r0) / (t1 - t0)
        if closing - own < c.min_speed or closing < c.min_ratio * own or across > c.max_drift * (a0 - a1) / (t1 - t0):
            return ""
        if max(q[1] for q in k.pts) < c.from_m or any(b[1] > a[1] + 1.5 for a, b in zip(p, p[1:])):
            return ""  # never was far away, or went back and forth
        return "right" if c.side_m <= r1 <= c.side_max_m else "left" if -c.side_max_m <= r1 <= -c.side_m else ""


def oncoming_speed(v: float, active: bool, turn, in_junction: bool) -> float | None:
    """Our speed for OncomingSide.update(), None = do not count passing vehicles now: nobody drives, or we are turning at a junction.

    2026-12-20, D89: two cars going straight on passed on our right during a left turn, as they always do. 15 s later the last car
    on the left was forgotten, the verdict was "wrong carriageway", and route following took the car over the pavement. Of the three
    verdicts in 75 drives this was the only one with sightings from a turn."""
    if in_junction or (turn is not None and turn.phase == "manual"):
        return None
    return v if active or (turn is not None and turn.manual and v > 1.0) else None
