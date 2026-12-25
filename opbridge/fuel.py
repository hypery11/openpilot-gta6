"""Low-fuel light and empty tank.

Above the minimap GTA6 draws three small icons (engine, fuel pump, ...); the pump turns red and pulses when fuel is low.
2026-12-19, D39: it was on from the start, after 2 km the car rolled to a stop in a live lane, and stuck recovery reversed three
times for nothing. Read from 47 recordings of that day: no false reading in 45, on in 12 of 13 and 13 of 13 windows of the two
drives before the tank ran dry."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

ICON = ((183, 856), (183, 783))  # centre at 1920x1080: right above the minimap, or above the turn instruction


def red_pump(bgr: np.ndarray) -> float:
    """How red the pump icon is (0..1), minus the red around it (tail lights and flowers pass behind the HUD)."""
    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080))
    best = 0.0
    for x, y in ICON:
        c = cv2.cvtColor(bgr[y - 20:y + 21, x - 20:x + 21], cv2.COLOR_BGR2HSV)
        red = ((c[..., 0] < 6) | (c[..., 0] > 165)) & (c[..., 1] > 130) & (c[..., 2] > 85)
        ring = red.copy()
        ring[8:33, 8:33] = False
        best = max(best, float(red[14:27, 14:27].mean()) - 3.0 * float(ring.sum()) / (41 * 41 - 25 * 25))
    return best


@dataclass
class FuelLight:
    """low: the light is on (judged over several pictures). empty: low, and the car moves neither forward nor backward when
    pushed; a car that is merely stuck, or that still drives on its last litres, is not empty."""

    on: float = 0.2
    window_s: float = 8.0
    min_n: int = 6
    fwd_s: float = 3.0  # throttle without any movement
    rev_s: float = 1.0  # reverse (stuck recovery) without any movement
    still_mps: float = 0.5
    moves_mps: float = 2.0
    low: bool = False
    empty: bool = False
    _seen: deque = field(default_factory=deque)  # (time, red or not)
    _fwd: float = 0.0
    _rev: float = 0.0
    _t: float | None = None

    def see(self, t: float, red: float) -> bool:
        """One picture; True = the light has just come on."""
        self._seen.append((t, red > self.on))
        while t - self._seen[0][0] > self.window_s:
            self._seen.popleft()
        if len(self._seen) < self.min_n:
            return False
        share, was = sum(r for _, r in self._seen) / len(self._seen), self.low
        self.low = share >= (0.3 if was else 0.7)
        if not self.low:
            self.empty = False  # refuelled, or another car
        return self.low and not was

    def push(self, now: float, v: float, throttle: float, reverse: float) -> bool:
        """Every control cycle, with the triggers sent last; True = the tank has just turned out to be empty."""
        dt = 0.0 if self._t is None else min(0.2, max(0.0, now - self._t))
        self._t = now
        if v >= self.still_mps:
            self._fwd = self._rev = 0.0
            self.empty = self.empty and v < self.moves_mps
            return False
        self._fwd += dt if throttle >= 0.25 else 0.0
        self._rev += dt if reverse >= 0.25 else 0.0
        was, self.empty = self.empty, self.empty or (self.low and self._fwd >= self.fwd_s and self._rev >= self.rev_s)
        return self.empty and not was
