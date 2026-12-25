"""Real metres per metre of configs/minimap_gta6.json.

GTA zooms the minimap: out when driving fast, back in over several seconds when slow. The configuration has one fixed scale, so the
route line was 1.1 to 6 times (median 2.8) farther away than we thought, while speed, turning circle and delay are in real metres.
Route following therefore turned far too early: on 56 recorded junctions, simulated in real metres, it cut right turns by 2.35 m and
left turns by 3.56 m (median). With this table it is 0.30 m and 0.99 m; with the exact scale 0.19 m and 0.90 m.

Measured 2026-12-19 from 69 stretches in 39 recordings (neighbouring minimap pictures aligned, compared with the metres driven). The
typical error is a factor 1.4; even a factor 2 costs far less than no correction."""

from __future__ import annotations

import numpy as np

SPEED_MPS = (0.0, 3.0, 6.0, 10.0, 15.0)
SCALE = (1.6, 2.6, 3.2, 3.7, 5.2)


class MapScale:
    """The scale for the present speed. It follows with a delay, as the zoom does: no jumps of the path when the speed changes."""

    TAU_S = 3.0

    def __init__(self) -> None:
        self.k = SCALE[0]
        self._t: float | None = None

    def update(self, now: float, v: float) -> float:
        target = float(np.interp(v, SPEED_MPS, SCALE))
        dt = None if self._t is None else now - self._t
        self._t = now
        if dt is None or not 0.0 <= dt < 2.0:
            self.k = target
        else:
            self.k += (target - self.k) * min(1.0, dt / self.TAU_S)
        return self.k
