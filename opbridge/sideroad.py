"""Does a road join ours from the side within sight ahead? Read from the minimap while the car stands.

A traffic light stands at a junction. Before the first drive the car stands because it was put there, not because openpilot has
stopped for something, so a red spot alone (a tower lamp, a billboard, tail lights) held it for up to 60 s (RedHold).

2026-12-26, all 43 start holds of 3 s and more looked at (D84-D372): 5 at a light close ahead, 5 at a light far down the road
(openpilot drives up to it and stops there by itself), 2 unclear, 31 false. Widening once a second through each of them:
- 5 holds at a close light 17-37 m; 49 stands at a light that was seen turning green 8.7-67.5 m (666 pictures), never twice in a row below 12 m;
- 26 of the 31 false ones at most 11.4 m (median of the hold). The other five: two T-junctions without lights, a junction whose
  red lamp was a sign, a road below an elevated motorway, a gap in the median strip (D372).
Pale city blocks by day look like road, so there everything counts as a junction: the car waits as before.
Rejected: bridging the median strip (gaps of 5, 8 and 12 m) keeps D372 and flags 9 to 24 more of the false ones."""
from __future__ import annotations

import cv2
import numpy as np

from opgta6.vision.minimap import MinimapConfig, MinimapRoute, road_masks

STEP = 0.5  # m, ground grid
X_M, Y_M = (-3.0, 45.0), 45.0  # ahead (the minimap ends there at a standstill) / to each side
RUN_M = 3.0  # a side road is at least this wide
LIMIT_M = 12.0  # widening of a side road
AGAIN = 2  # readings in a row without one


class SideRoad:
    """widening(picture): by how many metres the paved width beside our line grows somewhere ahead, on the side where it grows most."""

    def __init__(self, cfg: MinimapConfig, scale: float) -> None:
        """scale: real metres per metre of the configuration at a standstill (opbridge/mapscale.py)."""
        self.map, self.scale = MinimapRoute(cfg), scale
        self.x = np.arange(*X_M, STEP)
        self.y = np.arange(Y_M, -Y_M, -STEP)
        self.last: float | None = None
        self._free = 0

    def none_ahead(self, bgr: np.ndarray) -> bool:
        """True: no side road, in AGAIN pictures in a row. A minimap that cannot be read is no answer."""
        self.last = self.widening(bgr)
        self._free = self._free + 1 if self.last is not None and self.last < LIMIT_M else 0
        return self._free >= AGAIN

    def road(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Road pixels on the ground grid (rows: x ahead, columns: y from left to right), and our line's y in every row."""
        res = self.map.process(bgr)
        x0, y0, x1, y1 = self.map.roi_px
        roi, (w, h) = bgr[y0:y1, x0:x1], self.map.work_wh
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        p = self.map.ego_to_px(np.stack([X.ravel(), Y.ravel()], 1) / self.scale)
        u, v = (p[:, 0] * roi.shape[1] / w).reshape(X.shape), (p[:, 1] * roi.shape[0] / h).reshape(X.shape)
        flat = cv2.remap(roi, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        road = road_masks(cv2.cvtColor(flat, cv2.COLOR_BGR2HSV))[0]
        road &= (u > 4) & (u < roi.shape[1] - 5) & (v > 4) & (v < roi.shape[0] - 5)
        road = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8)) > 0
        line = np.zeros(len(self.x))
        if res.found and res.route_xy is not None and len(res.route_xy) > 1:
            q = np.asarray(res.route_xy, float) * self.scale
            line = np.where(self.x < q[0, 0], 0.0, np.interp(self.x, q[:, 0], q[:, 1]))
        return road, line

    def widening(self, bgr: np.ndarray) -> float | None:
        """None: our own road is not found on the minimap."""
        road, line = self.road(bgr)
        edge = np.full((2, len(self.x)), np.nan)
        for i, y0 in enumerate(line):
            j = int(np.argmin(np.abs(self.y - y0)))
            near = [k for k in range(max(0, j - 5), min(len(self.y), j + 6)) if road[i, k]]
            if near:
                a = b = min(near, key=lambda k: abs(k - j))
                off = np.flatnonzero(~road[i])
                a = int(off[off < a].max(initial=-1)) + 1
                b = int(off[off > b].min(initial=len(self.y))) - 1
                edge[:, i] = self.y[a] - y0, y0 - self.y[b]
        n, best = int(RUN_M / STEP), None
        for e in edge:
            seen = e[~np.isnan(e)]
            if len(seen) < 20:
                continue
            own = float(np.percentile(seen, 20))  # the side road takes up less than 80 % of the length
            e = np.nan_to_num(e, nan=-1.0)
            wide = max(float(e[k:k + n].min()) for k in range(len(e) - n))
            best = max(wide - own, -1e9 if best is None else best)
        return best
