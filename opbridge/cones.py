"""Traffic cones, barrels and barricades on the chase-camera frame (colour), as obstacles for the AEB.

Why: YOLO (COCO) has no cone or barricade class, so the AEB never saw road works. openpilot drove into
lane closures and pushed through cones, and GTA's road workers then pulled Lucia out of the car.
That happened on 2026-11-27/28 in cycles 70, 71, 72, 73 and 76.

GTA6 cones and barrels are a saturated orange with white reflective bands. They are reliable in daylight.
At night sodium street lights paint the whole road orange (cycle 82: 61 false AEB events on an elevated
highway), so the detector switches itself off when the scene below the horizon is dark.
Each blob becomes a detection named "cone" with its pixel box. opbridge/aeb.py measures its distance from
the bottom edge (ground contact), like any other obstacle.
"""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

Rect = tuple[float, float, float, float]  # normalised (x0, y0, x1, y1)


def cone_boxes(bgr: np.ndarray, ego: Rect | None = None, dets=(), horizon: float = 0.45,
               min_area: int = 40, min_h: int = 8, conf: float = 0.6, min_scene_v: float = 70.0) -> list:
    """Orange cones/barrels/barricades below the horizon → detection-like objects (name, conf, xyxy in pixels)."""
    H, W = bgr.shape[:2]
    small = cv2.resize(bgr, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # At night (mean brightness below the horizon < 70) sodium lights
    # turn the road and guard rails orange (H 12–15, S 160–190,
    # V 110–150), indistinguishable from cones (2026-11-28 round 82: on an elevated expressway AEB cut throttle / braked for
    # "cones" 61 times). Daytime work-zone scenes average 117–123, night 44
    if float(vv[int(horizon * h):].mean()) < min_scene_v:
        return []
    # Hue starts at 4: red taillights at night are H 0–3 (2026-11-28 round 81:
    # our own taillights were taken for a cone at 0 m and AEB kept braking)
    mask = ((hh >= 4) & (hh <= 18) & (ss >= 150) & (vv >= 110)).astype(np.uint8)
    mask[: int(horizon * h)] = 0
    mask[int(0.78 * h):, : int(0.19 * w)] = 0  # the minimap (bottom left) has orange/pink icons
    if ego is not None:  # our own car (orange cars, tail lights)
        ex0, ey0, ex1, ey1 = ego
        mask[max(0, int(ey0 * h)):int(ey1 * h) + 2, max(0, int(ex0 * w)):int(ex1 * w) + 1] = 0
    # cones are orange with white bands: close vertically so one cone is one blob
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    vehicles = []
    for d in dets:
        if getattr(d, "name", "") in ("car", "truck", "bus") and d.conf >= 0.35:
            x0, y0, x1, y1 = (float(v) for v in d.xyxy)
            vehicles.append((x0 / 2, y0 / 2, x1 / 2, y1 / 2))
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if area < min_area or bh < min_h or bw > 4 * bh or bh > 6 * bw:
            continue
        if area < 0.25 * bw * bh:
            continue  # thin outlines (painted stripes, a car's orange trim)
        inside = False
        for vx0, vy0, vx1, vy1 in vehicles:  # an orange car or a truck's livery, not a cone
            ix = max(0, min(x + bw, vx1) - max(x, vx0))
            iy = max(0, min(y + bh, vy1) - max(y, vy0))
            if ix * iy > 0.5 * bw * bh:
                inside = True
                break
        if inside:
            continue
        out.append(SimpleNamespace(name="cone", conf=conf, xyxy=(2.0 * x, 2.0 * y, 2.0 * (x + bw), 2.0 * (y + bh))))
    return out
