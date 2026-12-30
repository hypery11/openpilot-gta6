"""Which way the chase camera looks: the N mark on the edge of the minimap (it stands on every picture, about 1 in 10 hides it under
another icon). Unlike a yaw rate added up over time it does not drift, and in route following the added-up rate was off by 6 deg after
only 0.6 s (2184 windows, 2026-12-31)."""

from __future__ import annotations

import math

import numpy as np

from opbridge.crossing import camera_yaw_rate

CENTRE = (183, 1014)  # the player on the minimap, pixels of a 1920x1080 picture
BOX = (14, 860, 356, 1076)  # x0, y0, x1, y1: the minimap with its edge
MIN_SCORE = 0.7


def _mark() -> np.ndarray:
    """White N on a black disc, drawn (the public version ships no pictures from the game). Fitted to 281 marks, on 292 others of other
    drives the correlation is 0.90 in the median and 0.73 at the 1st percentile."""
    import cv2

    n, k = 15, 16
    g = np.full((n * k, n * k), 75, np.uint8)
    cv2.circle(g, (int(8.08 * k), int(7.5 * k)), int(7.5 * k), 10, -1)
    x0, x1, y0, y1 = (int(q * k) for q in (5.39, 10.08, 3.81, 10.57))
    for a, b in (((x0, y0), (x0, y1)), ((x1, y0), (x1, y1)), ((x0, y0), (x1, y1))):
        cv2.line(g, a, b, 255, int(1.19 * k))
    return cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA)


_tpl: np.ndarray | None = None


def camera_bearing(bgr: np.ndarray) -> float | None:
    """Bearing of the camera, deg clockwise from north; None = mark hidden."""
    global _tpl
    import cv2

    if _tpl is None:
        _tpl = _mark()
    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = BOX
    m = cv2.matchTemplate(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), _tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(m)
    if score < MIN_SCORE:
        return None
    cx, cy = x + x0 + _tpl.shape[1] / 2, y + y0 + _tpl.shape[0] / 2
    return (-math.degrees(math.atan2(cx - CENTRE[0], CENTRE[1] - cy))) % 360.0


class Compass:
    """Camera heading over time. While the mark is hidden it goes on with the turn of the chase camera, which follows the car
    (camera_yaw_rate; 1.0 deg off after 0.5 s in the median, 5.1 at the 90th percentile): good for what happened in the last moments,
    not for a direction."""

    def __init__(self, jump_deg: float = 25.0, slip_deg: float = 10.0) -> None:
        self.jump_deg = jump_deg  # another white spot taken for the mark, 7 of 24633 readings: a jump needs a second reading
        self.slip_deg = slip_deg
        self.h = 0.0  # rad, left positive
        self.t: float | None = None
        self.seen_t = -1e9
        self.slipped = False  # the heading was just corrected by more than slip_deg: older ones do not fit it
        self._other: float | None = None

    def update(self, t: float, bearing: float | None, arrow_deg: float | None) -> float:
        """bearing: camera_bearing() of this picture; arrow_deg: minimap arrow → heading (rad, left positive)."""
        if self.t is not None:
            self.h += camera_yaw_rate(arrow_deg) * (t - self.t)
        self.t, self.slipped = t, False
        if bearing is None:
            return self.h
        b = -math.radians(bearing)
        off = abs(_apart(b, self.h))
        if off > self.jump_deg and t - self.seen_t < 1.0 and (self._other is None or abs(_apart(b, self._other)) > self.jump_deg):
            self._other = b
            return self.h
        self.slipped = off > self.slip_deg
        self.h, self.seen_t, self._other = b, t, None
        return self.h


def _apart(a: float, b: float) -> float:
    return math.degrees((a - b + math.pi) % (2 * math.pi) - math.pi)
