"""Cross traffic while the bridge itself drives through a junction: a vehicle that is about to cross our path.

The AEB looks at where things are now: a vehicle coming from the side counts only once it is in front of us. 2026-12-19 (D19): a
van came from the left across a junction at 4 m/s, in plain view for 1.6 s; the brake came on at a gap of 0 m, a police car was
right behind it. openpilot sees cross traffic itself, so this is only asked while the bridge follows the GPS route.

Works on the YOLO boxes the AEB uses anyway: ground position of each vehicle, its speed over ground (our own turning taken
out: at 0.4 rad/s a parked car 14 m away moves through the picture at 5 m/s), and whether it gets in front of us within
horizon_s. Pure Python, no extra model.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

NAMES = ("car", "truck", "bus", "motorcycle")


# The chase camera follows the car: it turns this many deg/s per degree between camera and car (the minimap arrow). Measured 2026-12-20
# against the north mark on the minimap, 22 drives, 427 windows of 0.6 s: 1.0 to 1.1 at every speed
CAMERA_FOLLOW_PER_S = 1.0


def camera_yaw_rate(arrow_deg: float | None) -> float:
    """Yaw rate (rad/s, left positive) of the chase camera. It is not the car's: in a corner the camera lags behind and catches up
    afterwards. With the car's rate, an oncoming car 20 m away in its own lane seemed to move sideways at 5-10 m/s: 19 of 32 stops for
    cross traffic on 2026-12-20 were for nothing, most of them while leaving a junction. Replayed, judged by the pictures: needless 12 -> 3
    of 19, really crossing 4 -> 6 of 7; older drives with the pickup 2 -> 0 of 7 and 16 -> 14 of 21."""
    return 0.0 if arrow_deg is None else -math.radians(CAMERA_FOLLOW_PER_S * max(-60.0, min(60.0, arrow_deg)))


@dataclass
class CrossConfig:
    min_conf: float = 0.3
    horizon_s: float = 1.8  # gets in front of us within this time
    reach_m: float = 3.5  # in front of the bumper, plus what we drive in horizon_s
    behind_m: float = 1.0  # beside our nose counts too
    half_w_m: float = 1.3  # half of our own width plus a little
    far_m: float = 22.0  # ground positions further away are too coarse
    min_speed: float = 2.3  # m/s sideways over ground
    yaw_tol: float = 0.6  # share of the correction for our own turning that may be wrong
    min_s: float = 0.25  # seen for at least this long
    min_hits: int = 3
    window_s: float = 0.7  # speed is measured over this time
    max_gap_s: float = 0.4
    hold_s: float = 0.5  # stay stopped this long after the last sighting
    max_wait_s: float = 12.0  # endless traffic: after standing this long …
    pause_s: float = 3.0  # … only the AEB counts for this long
    gap_s: float = 1.5  # a shorter gap between two vehicles does not start the waiting time again


@dataclass
class _Track:
    pts: list = field(default_factory=list)  # (t, ahead of our bumper m, left edge m, right edge m)


class CrossTraffic:
    """update() once per detection frame while the bridge drives; `hold` is True while something is about to cross our path."""

    def __init__(self, cfg: CrossConfig | None = None) -> None:
        self.cfg = cfg or CrossConfig()
        self.tracks: list[_Track] = []
        self.hold = False
        self.what = ""
        self._until = self._pause = -1e9
        self._since: float | None = None
        self._last = -1e9
        self._turn: deque[tuple[float, float]] = deque(maxlen=40)  # (t, yaw rate)

    def reset(self) -> None:
        self.tracks.clear()
        self.hold, self.what, self._since, self._until = False, "", None, -1e9

    def update(self, now: float, dets, ego, v: float, yaw_rate: float, *, focal_w: float, aspect: float, height_m: float, pitch_deg: float,
               ego_len_m: float = 4.5, heading_deg: float = 0.0, curv: float = 0.0) -> bool:
        """dets: (name, confidence, (x0, y0, x1, y1)) and ego (our own car's box) with coordinates 0..1; focal_w: focal length /
        picture width; yaw_rate: of the camera, left positive; heading_deg: our car relative to the camera, right positive; curv:
        curvature of the planned path, right positive."""
        c = self.cfg

        def ground(y: float) -> float:
            a = math.radians(pitch_deg) + math.atan2((y - 0.5) / aspect, focal_w)
            return height_m / math.tan(a) if a > math.radians(1.0) else math.inf

        front = ground(ego[3]) + ego_len_m
        if not math.isfinite(front):
            return self.hold
        ego_x = 0.5 * (ego[0] + ego[2])
        tan_h = math.tan(math.radians(max(-30.0, min(30.0, heading_deg))))
        self._turn.append((now, yaw_rate))
        seen = []
        for name, conf, (x0, y0, x1, y1) in dets:
            if name not in NAMES or conf < c.min_conf or y1 > 0.985:
                continue
            w = min(x1, ego[2]) - max(x0, ego[0])
            if w > 0.5 * min(x1 - x0, ego[2] - ego[0]) and y1 > ego[1]:
                continue  # our own car, or hidden behind it: its wheels are not visible
            d = ground(y1)
            if d - front > c.far_m or d - front < -ego_len_m:
                continue
            seen.append((d - front, (x0 - ego_x) * d / focal_w, (x1 - ego_x) * d / focal_w, name, d))
        self.tracks = [k for k in self.tracks if now - k.pts[-1][0] <= c.max_gap_s]
        free = list(range(len(seen)))
        for k in self.tracks:
            t, a, l0, r0 = k.pts[-1][:4]
            dt = now - t
            vl = (l0 - k.pts[-2][2]) / (t - k.pts[-2][0]) if len(k.pts) > 1 and t > k.pts[-2][0] else 0.0
            vl = max(-12.0, min(12.0, vl))

            def miss(i: int, a=a, l0=l0, r0=r0, vl=vl, dt=dt) -> float:
                s = seen[i]
                return abs(s[0] - a) + min(abs(s[1] - l0 - vl * dt), abs(s[2] - r0 - vl * dt))

            best = min(free, key=miss, default=None)
            if best is not None and miss(best) < 1.2 + 8.0 * dt:
                k.pts.append((now, *seen[best][:3], *seen[best][3:]))
                free.remove(best)
        self.tracks += [_Track([(now, *seen[i][:3], *seen[i][3:])]) for i in free]
        self.what = ""
        for k in self.tracks:
            if k.pts[-1][0] == now and self._crosses(k, v, tan_h, curv):
                s = k.pts[-1]
                self.what = f"{s[4]} {s[1]:.0f} m ahead, {0.5 * (s[2] + s[3]):+.0f} m to the side"
                self._until = now + c.hold_s
                break
        hold = now < self._until and now >= self._pause
        if hold:
            self._last = now
            self._since = self._since if self._since is not None else now
        if v > 0.5 or now - self._last > c.gap_s:
            self._since = None  # we got going, or the junction was clear: the next wait starts from zero
        if hold and self._since is not None and now - self._since > c.max_wait_s:
            self._pause, hold, self._since = now + c.pause_s, False, None
        self.hold = hold
        return hold

    def _crosses(self, k: _Track, v: float, tan_h: float, curv: float) -> bool:
        c = self.cfg
        t1 = k.pts[-1][0]
        p = [q for q in k.pts if t1 - q[0] <= c.window_s]
        if len(p) < c.min_hits or t1 - p[0][0] < c.min_s:
            return False
        dt = t1 - p[0][0]
        a1, l1, r1, d = k.pts[-1][1], k.pts[-1][2], k.pts[-1][3], k.pts[-1][5]
        # the edges say the same unless one is cut off by the picture or hidden: the slower one counts
        vl, vr = (l1 - p[0][2]) / dt, (r1 - p[0][3]) / dt
        if vl * vr <= 0.0:
            return False
        side = min(vl, vr, key=abs)
        w = [y for t, y in self._turn if p[0][0] <= t <= t1]
        own = (sum(w) / len(w) if w else 0.0) * d  # turning left moves everything to the right
        side -= own
        if abs(side) < c.min_speed + c.yaw_tol * abs(own):
            return False
        ahead = (a1 - p[0][1]) / dt + v  # over ground, along our axis
        ahead = max(-15.0, min(15.0, ahead))
        reach = c.reach_m + max(0.0, v) * c.horizon_s
        for i in range(1, 10):
            tau = c.horizon_s * i / 9
            a = a1 + ahead * tau
            if not -c.behind_m <= a <= reach:
                continue
            s = max(0.0, a + 2.0)  # from the middle of our car
            mid = s * tan_h + max(-2.0, min(2.0, 0.5 * curv * s * s))
            if l1 + side * tau < mid + c.half_w_m and r1 + side * tau > mid - c.half_w_m:
                return True
        return False


@dataclass
class SideConfig:
    min_conf: float = 0.35
    near_bottom: float = 0.70  # box bottom below this share of the picture height: beside us, not ahead
    min_height: float = 0.20  # box at least this share of the picture height: close by
    edge: float = 0.80  # right turn: box reaches right of this; left turn: starts left of 1 - edge
    inner: float = 0.55  # right turn: box starts right of this (not a car ahead of us); left turn: ends left of 1 - inner
    max_v: float = 2.0  # only while starting or creeping (m/s): never brake in the middle of a moving turn
    hold_s: float = 0.5  # stay stopped this long after the last sighting
    max_wait_s: float = 4.0  # a parked car beside us does not go away: after waiting this long …
    pause_s: float = 5.0  # … only the AEB counts for this long
    # At speed (v >= max_v): route following steers toward a side where a vehicle is right beside us → no steering that way
    guard_min_steer: float = 0.15  # stick share: smaller corrections are not a move toward that side (to begin with)
    guard_seen_s: float = 0.3  # the vehicle was seen this recently
    guard_brake: float = 0.3  # and slow down a little so that it can pass (above 3 m/s)
    guard_max_s: float = 2.0  # a parked car beside a corner does not go away: steer again after this long …
    guard_pause_s: float = 5.0  # … and do not hold back again for this long


def beside_box(boxes, side: str, cfg: SideConfig | None = None):
    """The first vehicle box (name, confidence, (x0, y0, x1, y1), 0..1, our own car already left out) right beside us on the side
    we turn to, or None. In the chase picture our car fills about x 0.39-0.61, y 0.50-0.85."""
    c = cfg or SideConfig()
    for name, conf, (x0, y0, x1, y1) in boxes:
        if name not in NAMES or conf < c.min_conf or y1 < c.near_bottom or y1 - y0 < c.min_height:
            continue
        if x0 < 0.05 and y1 > 0.9 and x1 < 0.4:
            continue  # the minimap in the lower left corner, read as a car together with the road around it
        if side == "right" and x1 > c.edge and x0 > c.inner:
            return name, conf, (x0, y0, x1, y1)
        if side == "left" and x0 < 1.0 - c.edge and x1 < 1.0 - c.inner:
            return name, conf, (x0, y0, x1, y1)
    return None


def alongside(boxes) -> set[str]:
    """Sides ("left", "right") on which a vehicle is in the lane beside us, as wide as the chase picture shows it: next to us or up to a
    few metres behind or ahead. For lane changes: openpilot's own blind-spot input, which a Civic of 2022 does not have.
    2026-12-31: a vehicle was there in 17 of the 42 lane changes the bridge asked for."""
    out = set()
    for name, conf, (x0, y0, x1, y1) in boxes:
        if name not in NAMES or conf < 0.35 or y1 < 0.62 or y1 - y0 < 0.12 or (x0 < 0.05 and y1 > 0.9 and x1 < 0.4):
            continue  # the last one: the minimap read as a car, see beside_box
        if x0 < 0.33 and x1 < 0.45:
            out.add("left")
        elif x1 > 0.67 and x0 > 0.55:
            out.add("right")
    return out


class SideHold:
    """Route following is about to start (or creep) into a turn while a vehicle is right beside us on that side: wait for it.

    2026-12-21 (D92): route following had to turn right from the straight-on lane, stopped once for the car ahead, then pulled away at
    full lock across the right lane: a van came up from behind in that lane and we hit it 0.8 s later. Neither the AEB nor the cross
    traffic check looks beside us. Replayed over the 60 turns since 2026-12-20: a vehicle beside us on the turn side while route
    following asked for throttle in 13 turns, mostly for 1-3 s (parked trucks at the corner, cars in the next lane); a parked one
    does not leave, so the wait ends after max_wait_s and only the AEB counts for pause_s."""

    def __init__(self, cfg: SideConfig | None = None) -> None:
        self.cfg = cfg or SideConfig()
        self.hold = False
        self.what = ""
        self._last = -1e9
        self._since: float | None = None
        self._pause = -1e9
        self.beside_t = {"left": -1e9, "right": -1e9}
        self.guard = False
        self._g_since: float | None = None
        self._g_pause = -1e9

    def reset(self) -> None:
        self.hold, self.what, self._since = False, "", None
        self.guard, self._g_since = False, None
        self.beside_t = {"left": -1e9, "right": -1e9}

    def update(self, now: float, boxes, side: str | None, v: float, route: bool = False) -> bool:
        """side: the side route following turns to right now (None: not turning); v: our speed (m/s); route: route following
        drives (any phase): remember when a vehicle was right beside us on either side, for steer()."""
        c = self.cfg
        if route:
            for s in ("left", "right"):
                if beside_box(boxes, s, c) is not None:
                    self.beside_t[s] = now
        if side not in ("left", "right"):
            self.hold, self.what, self._since = False, "", None
            if not route:
                self.reset()
            return False
        b = beside_box(boxes, side, c) if v < c.max_v else None
        if b is not None:
            self._last, self.what = now, f"{b[0]} on the {side}"
        hold = now - self._last <= c.hold_s and v < c.max_v and now >= self._pause
        if hold:
            self._since = self._since if self._since is not None else now
            if now - self._since > c.max_wait_s:
                self._pause, hold, self._since = now + c.pause_s, False, None
        else:
            self._since = None
        self.hold = hold
        return hold

    def steer(self, now: float, st: float, v: float) -> tuple[float, bool]:
        """Route following at speed steers toward a side where a vehicle is right beside us: no steering that way (st: stick,
        left negative). 2026-12-21 D94: route following cut from the straight-on lane toward the left-turn lane at 25 km/h while a
        car came up in that lane; we touched it and kept steering into it for 1.5 s, its driver got out. Replayed over all route
        following since 2026-12-20 (2756 s): steering toward a vehicle beside us 69 s (2.5 %). Returns (stick, acting)."""
        c = self.cfg
        # Once it acts, any wish toward that side counts: the follower starts again from the 0 we sent, its next wish is only 0.12
        # (v0.8.0-v0.10.1: 21 of 23 acts ended after 0.05 s, 2026-12-31 D422)
        least = 1e-3 if self.guard else c.guard_min_steer
        side = "left" if st <= -least else "right" if st >= least else None
        act = (side is not None and v >= c.max_v and now - self.beside_t[side] <= c.guard_seen_s and now >= self._g_pause)
        if act:
            self._g_since = self._g_since if self._g_since is not None else now
            if now - self._g_since > c.guard_max_s:
                self._g_pause, act, self._g_since = now + c.guard_pause_s, False, None
        else:
            self._g_since = None
        self.guard = act
        if act:
            self.what = f"vehicle on the {side}"
            return 0.0, True
        return st, False
