"""The GPS line of the last moments, carried along with the car.

The line on the minimap does not move in the world, but one picture of it is not reliable: its first metres fade out near the arrow
and are read in one picture and not in the next. Route following aims 4-9 m ahead, just there. 2026-12-31, recorded stretches at the
program's 10 readings a second against the readings before and after: the bearing to the line 5 m ahead was off by more than 10 deg in
7 % of the pictures, and errors of that size alone make the car swing from side to side in the closed loop (scratch/op10/mem_loop2.py).
The real follower over 118 recorded stretches (scratch/op10/follow_open.py): the aim point jumped by more than 8 deg 4.3 times per 10 s
in turns and 6.2 after them, with the memory 0.9 and 4.4. Not cured: a broken stream in which the arrow itself stands still.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

RADII_M = np.arange(3.0, 13.0)  # the part the follower aims at: here the readings are put together, metre by metre


class RouteMemory:
    def __init__(self, keep_s: float = 0.8, far_m: float = 3.0) -> None:
        self.keep_s = keep_s
        self.far_m = far_m  # readings further apart than this are simply "different"
        self.q: deque = deque()  # (time, drawn points in the world)
        self.x = self.y = 0.0
        self.t: float | None = None

    def clear(self) -> None:
        self.q.clear()
        self.t = None

    def update(self, t: float, route_xy, fill_m: float, heading: float, nose: float, v: float, k: float = 1.0):
        """route_xy: the line in the camera frame (map metres, x forward, y left) starting with a straight fill of fill_m from the car;
        heading: of the camera, nose: of the car (rad, left positive); v: m/s; k: real metres per map metre → (line, fill) in the same
        frame and units, as the readings of the last keep_s together show it from here."""
        c, s = math.cos(heading), math.sin(heading)
        if self.t is not None:
            # Along the nose, not along the camera, which lags in bends: 558 moments of turning by more than 12 deg/1.2 s, readings before
            # and after disagree by 0.1 deg on average like this, by 5.1 deg with the camera's direction (scratch/op10/travel_dir.py)
            self.x += v * (t - self.t) * math.cos(nose)
            self.y += v * (t - self.t) * math.sin(nose)
        self.t = t
        x, y = self.x, self.y
        p = np.asarray(route_xy, float) * k
        d = p[_arc(p) >= fill_m * k - 0.05]
        while self.q and t - self.q[0][0] > self.keep_s:
            self.q.popleft()
        if len(d) >= 2:
            self.q.append((t, np.stack([x + d[:, 0] * c - d[:, 1] * s, y + d[:, 0] * s + d[:, 1] * c], axis=1)))
        if len(self.q) < 3:
            return route_xy, fill_m
        here = []
        for _, w in self.q:
            e = w - (x, y)
            here.append(_ahead(np.stack([e[:, 0] * c + e[:, 1] * s, -e[:, 0] * s + e[:, 1] * c], axis=1)))
        near, last = [], None
        for r in RADII_M:
            at = [(q, i) for i, q in enumerate(_at(b, r) for b in here) if q is not None]
            if len(at) < 2:
                continue
            q = np.array([p for p, _ in at])
            d = np.minimum(np.hypot(*(q[:, None] - q[None]).transpose(2, 0, 1)), self.far_m).mean(axis=1)
            j = int(np.argmin(d - 1e-3 * np.arange(len(d))))  # agrees best with the others; the newest of equals
            near.append(q[j])
            last = (here[at[j][1]], r)
        if last is None:
            return route_xy, fill_m
        far = last[0]  # beyond that: the rest of the line the last point came from
        d = np.hypot(far[:, 0], far[:, 1])
        line = np.vstack([near, far[int(np.nonzero(d >= last[1])[0][0]):]])
        return np.vstack([[0.0, 0.0], line]) / k, float(np.hypot(*line[0])) / k


def _ahead(p: np.ndarray) -> np.ndarray:
    """What is left of the line from the point nearest to the car on (only near its start: a route may come back past us)."""
    d = np.hypot(p[:, 0], p[:, 1])
    return p[int(np.argmin(np.where(_arc(p) <= 10.0, d, np.inf))):]


def _arc(p: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def _at(p: np.ndarray, r: float) -> np.ndarray | None:
    """The first point of the line r metres away from the car, None if it is not drawn there."""
    d = np.hypot(p[:, 0], p[:, 1])
    i = np.nonzero((d[:-1] < r) & (d[1:] >= r))[0]
    if not len(i):
        return None
    f = (r - d[i[0]]) / (d[i[0] + 1] - d[i[0]])
    return p[i[0]] + f * (p[i[0] + 1] - p[i[0]])
