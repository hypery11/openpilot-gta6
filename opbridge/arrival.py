"""Stop at the destination. openpilot has no destinations: until 2026-12-31 it drove on past the pin without a route (D341: for 60 s, off the
highway and over the double yellow line).

Everything comes from the minimap. 197 recorded arrivals (scratch/op10/dest_px.py, dest_gone.py): the distance counts down in whole
metres; the route line gets shorter and is used up about 28 m before the pin, only the pin's own picture is left (160 pixels of it);
11 m before the pin that goes too. In 239 drives (13160 looks, dest_mid.py) neither happened anywhere else, except with the
route behind the car, and then the distance is long. A pin beside the road: the line is used up the same way, the pin stays.

- On the way there only openpilot's set speed comes down, early enough for the 0.5 m/s² it slows by at most for a set speed.
- From the end of the line the bridge brakes to a stop after about 20 m, openpilot goes on steering.
- Then nobody drives until there is a new destination or the driver engages again."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class ArrivalConfig:
    look_m: float = 700.0  # further away than this nothing changes
    ease: float = 0.42  # m/s²: how fast the set speed comes down (openpilot 1.0: 0.5 at most, get_cruise_accel)
    ahead_s: float = 2.0  # openpilot smooths its own speed over 2 s: set what is due that much later
    creep_kph: float = 20.0
    line_out_m: float = 30.0  # down to creep_kph here
    near_m: float = 60.0  # the end of the line only counts with less than this to go
    pin_px: int = 250  # fewer route pixels: only the pin is left (160)
    none_px: int = 100  # not even the pin
    line_px: int = 300  # surely a line
    after_line_m: float = 20.0  # stop this far after the end of the line ...
    after_pin_m: float = 8.0  # ... or after the pin went
    brake_from: float = 1.0  # m/s²: brake as late as this allows
    brake_max: float = 2.5
    blind_s: float = 8.0  # the distance is not drawn any more from about 25 m on: count on with the speed
    still_mps: float = 0.5
    still_s: float = 0.6
    still_early_s: float = 3.0  # standing before the stopping point (traffic ahead): near enough
    missed_m: float = 30.0  # this far past it without stopping (driver on the gas): forget it


class Arrival:
    def __init__(self, cfg: ArrivalConfig | None = None) -> None:
        self.cfg = cfg or ArrivalConfig()
        self.px: deque[tuple[float, int]] = deque(maxlen=2)  # (time, route pixels), from the reader thread
        self.last_event = ""
        self._t: float | None = None
        self.reset()

    def reset(self) -> None:
        self.phase = ""  # "near" → "last" (the line is used up) → "arrived"
        self.left: float | None = None
        self._left_t = -1e9
        self.togo = 0.0  # metres to the stopping point ("last")
        self.pin_gone = self.braking = False
        self._still_t: float | None = None

    def see(self, t: float, px: int) -> None:
        """Navigation-coloured pixels on the minimap (minimap_dest.route_px)."""
        self.px.append((t, px))

    def _looks(self, now: float, ok) -> bool:
        q = list(self.px)
        return len(q) == 2 and now - q[0][0] < 1.5 and all(ok(p) for _, p in q)

    def update(self, now: float, v: float, left_m: float | None, ours: bool) -> str:
        """left_m: distance to go (RouteSpeed.left), None = not known; ours: openpilot or route following drives. → an event or ""."""
        c = self.cfg
        dt = 0.0 if self._t is None else min(0.5, max(0.0, now - self._t))
        self._t = now
        line = self._looks(now, lambda p: p >= c.line_px)
        if self.phase == "arrived":
            if left_m is not None and left_m > c.near_m and line:
                self.reset()
                return self._say("new destination")
            return ""
        if not ours:
            self.reset()
            return ""
        if left_m is not None:
            self.left, self._left_t = left_m, now
        elif self.left is not None:
            self.left = self.left - v * dt if now - self._left_t < c.blind_s else None
        if self.phase != "last":
            self.phase = "near" if self.left is not None and self.left < c.look_m else ""
            if self.phase and self.left < c.near_m and self._looks(now, lambda p: p < c.pin_px):
                self.phase, self.togo = "last", c.after_line_m
                return self._say(f"end of the route line, {max(0.0, self.left):.0f} m to the pin: stopping")
            return ""
        self.togo -= v * dt
        if line or self.togo < -c.missed_m:
            self.reset()
            return self._say("not stopping after all: " + ("there is a route line again" if line else "driven past"))
        if not self.pin_gone and self._looks(now, lambda p: p < c.none_px):
            self.pin_gone, self.togo = True, min(self.togo, c.after_pin_m)
        if v > c.still_mps:
            self._still_t = None
            return ""
        self._still_t = now if self._still_t is None else self._still_t
        if now - self._still_t >= (c.still_s if self.braking else c.still_early_s):
            self.phase = "arrived"
            return self._say("arrived at the destination")
        return ""

    def _say(self, what: str) -> str:
        self.last_event = what
        return what

    def cruise_kph(self, v: float) -> float | None:
        """openpilot's set speed on the way to the destination; None = as usual."""
        c = self.cfg
        if self.phase == "last":
            return c.creep_kph
        if self.phase != "near" or self.left is None:
            return None
        return 3.6 * math.sqrt((c.creep_kph / 3.6) ** 2 + 2.0 * c.ease * max(0.0, self.left - c.line_out_m - c.ahead_s * v))

    def decel(self, v: float) -> float:
        """Deceleration (m/s², positive) to stop at the stopping point; 0 = not yet, or standing (no L2 then: that is reverse)."""
        c = self.cfg
        if self.phase != "last" or v <= c.still_mps:
            return 0.0
        need = v * v / (2.0 * max(1.0, self.togo))
        self.braking = self.braking or need >= c.brake_from
        return min(c.brake_max, max(c.brake_from, need)) if self.braking else 0.0

    @property
    def close(self) -> bool:
        """The end of the route line is due: look at the minimap more often."""
        return self.phase == "last" or (self.phase == "near" and self.left is not None and self.left < 2.0 * self.cfg.near_m)

    @property
    def hold(self) -> bool:
        """No throttle any more."""
        return self.phase == "arrived" or (self.phase == "last" and self.braking)
