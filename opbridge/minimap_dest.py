"""Direction of the navigation cyan (route / destination pin) on the minimap: lets the car head for the destination even
when the minimap draws no route (opbridge/run.py); also used on foot (tools/walk_to.py)."""

from __future__ import annotations

import math

import numpy as np

# Minimap (bottom left) and player arrow position on a 1920×1080 frame
MAP_X0, MAP_Y0, MAP_X1, MAP_Y1 = 18, 868, 346, 1064  # the pin sticks out of the minimap frame when it is at the edge
ARROW_X, ARROW_Y = 183.0, 1014.0


def route_px(bgr: np.ndarray) -> int:
    """Number of navigation-cyan pixels (route line + destination pin) on the minimap of a 1920×1080 frame.

    2026-12-25 D341: the remaining distance was unreadable in daylight from 21 s on (the templates gave nothing, tesseract read
    252 as 292 and 177 as 1), so the arrival at ~33 s went unseen and openpilot drove on for 60 s without a route, down an exit
    and onto a local road (left wheels over the double yellow at the end). The game removes the route line at the pin: with a
    route the minimap shows ~1100-1600 of these pixels, after the arrival 0."""
    import cv2

    hsv = cv2.cvtColor(bgr[MAP_Y0:MAP_Y1, MAP_X0:MAP_X1], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 76) & (hsv[..., 0] <= 92) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 185)
    return int(m.sum())


def cyan_direction(bgr: np.ndarray) -> tuple[float, float] | None:
    """Direction (degrees, 0 = straight ahead of the camera, right positive) and median distance (px) of the navigation cyan
    pixels on the minimap; not visible → None."""
    import cv2

    crop = bgr[MAP_Y0:MAP_Y1, MAP_X0:MAP_X1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Route line / pin: H 85–90, V 200–255; water on the minimap: H
    # 91–96, V 120–150 (measured 2026-11-20) → separate by brightness
    m = (hsv[..., 0] >= 76) & (hsv[..., 0] <= 92) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 185)
    ys, xs = np.nonzero(m)
    if len(xs) < 6:
        return None
    dx = xs + MAP_X0 - ARROW_X
    dy = ys + MAP_Y0 - ARROW_Y
    d = np.hypot(dx, dy)
    far = (d >= 12) & (d <= 60)
    if far.sum() < 4:
        # The line is all next to the arrow (arrived), or only the distant pin is visible (at the edge)
        if (d < 12).sum() >= 4:
            return 0.0, float(np.median(d))
        far = d > 12
        if far.sum() < 4:
            return None
    dist = float(np.median(d[far]))
    ang = np.degrees(np.arctan2(dx[far], -dy[far]))
    # Median of the angles (avoid the ±180 wrap: center on the circular mean)
    c = math.degrees(math.atan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean()))
    rel = (ang - c + 180.0) % 360.0 - 180.0
    return float(c + np.median(rel)), dist


def road_around_arrow(bgr: np.ndarray, r0: float = 10.0, r1: float = 14.0, night_blue: bool = False,
                      blocks: bool = False) -> tuple[float, float]:
    """How much of the ring r0–r1 px around the player's arrow is road and how much is terrain (fractions 0–1).
    The ring hugs the arrow's disc (radius ~9 px): a wider one reached across a grass median to the carriageway
    next to it and read "on the road" (2026-11-27 cycle 17).

    Road = the minimap's beige/gray road paint (low saturation, or orange-ish hue) plus the cyan route drawn on it;
    terrain = the green fill. The arrow's own dark disc is inside r0. Measured 2026-11-27 (daytime): on a road
    0.6–1.0 road, in woods / on a grass median 0.0–0.05 road with ≥ 0.8 green; dirt tracks are drawn as roads.
    At dusk/night the fill turns dark teal (H 82–89, V ~45) and roads dim gray (S ~25, V ~80); both are handled.
    night_blue: also count the blue-gray night road paint of the city districts (H 120–126, S 40–57, V 68–77);
    building blocks (S 113–146, V ~30) and water (S 110–135, V 52–67) stay out. Off by default because only the start
    check is measured with it: 2026-12-23 D157, D111, D123 were refused in real lanes (0.17, 0.13, 0.18), with the band
    all 15 night city starts read 0.49–1.0 and the grass start D119 stays 0.13.

    blocks: at night the dark-blue city blocks (buildings, yards, sidewalks: H 116–138, S ≥ 90, V ≤ 45) count as terrain.
    2026-12-23 D157: openpilot drove along a sidewalk on an unmarked street, the arrow stood on block colour and OffRoad
    (green only) never fired. One picture a second of 117 drives while moving: 21 on block colour, all 21 off the road by eye
    (sidewalk, garden, forecourt); with OffRoad's limits 11 new hits, no wrong one. Night water (V 52–67) and night road
    (S 40–57) stay out."""
    import cv2

    h_img, w_img = bgr.shape[:2]
    sx, sy = w_img / 1920.0, h_img / 1080.0
    ax, ay = ARROW_X * sx, ARROW_Y * sy
    ra, rb = r0 * sx, r1 * sx
    x0, x1 = int(ax - rb - 1), int(ax + rb + 2)
    y0, y1 = int(ay - rb - 1), int(ay + rb + 2)
    crop = bgr[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int32)
    yy, xx = np.mgrid[max(0, y0):max(0, y0) + crop.shape[0], max(0, x0):max(0, x0) + crop.shape[1]]
    d = np.hypot(xx - ax, yy - ay)
    ring = (d >= ra) & (d <= rb)
    n = int(ring.sum())
    if n == 0:
        return 0.0, 0.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cyan = (h >= 70) & (h <= 96) & (s >= 35) & (v >= 185)
    # Road: gray (low saturation; at dusk S 25, V 80) or daytime beige (H ≤ 40) + navigation cyan drawn on the road
    road = ((s < 40) & (v > 55)) | ((h <= 40) & (s < 70) & (v > 90)) | cyan
    if night_blue:
        road |= (h >= 105) & (h <= 135) & (s < 75) & (v >= 55) & (v <= 110)
    # Grass: green by day (H 52–63, S 54–77, V 112–119); dark cyan at dusk/night (H 82–89, S 170–200, V 42–48).
    # Water does not count: by day H 89–101 but V 100–175, at night H 117–132
    green = (((h > 40) & (h < 78) & (s >= 30)) | ((h >= 78) & (h <= 100) & (s >= 100) & (v <= 80))) & ~cyan
    if blocks:
        green |= (h >= 105) & (h <= 140) & (s >= 90) & (v <= 45) & ~cyan
    road &= ~green  # pale grass (S 30–40) passed the gray test too: road + terrain summed to 1.2 in a field (cycle 20)
    return float((road & ring).sum()) / n, float((green & ring).sum()) / n


class OffRoad:
    """Debounced "the minimap shows us off the road" (woods, fields, grass medians).

    openpilot finds lane lines and road edges in tree lines and dirt, so off the road its "lane found" is not
    a reason to hand back to it, and having been engaged there does not mean we are in road traffic
    (2026-11-27 cycle 1: four handoffs in a forest with lane probabilities ~0.01, then "in traffic -> no turnaround",
    and the pickup ended on its side). The minimap is the game's own map, so it does not have that problem."""

    def __init__(self, max_road: float = 0.12, min_green: float = 0.7, on_road: float = 0.2,
                 hold_s: float = 1.0, stale_s: float = 2.0) -> None:
        self.max_road, self.min_green, self.on_road = max_road, min_green, on_road
        self.hold_s, self.stale_s = hold_s, stale_s
        self.since: float | None = None  # first reading of the current off-road stretch
        self.last_t = -1e9
        self.last: tuple[float, float] | None = None
        self.state = False

    def update(self, t: float, ring: tuple[float, float] | None) -> bool:
        """ring = road_around_arrow(...) from a frame with the minimap visible, or None (hidden: no change).
        min_green 0.7: the destination pin or the minimap's edge can cover part of the ring (a median read
        road 0.06 / terrain 0.73); real off-road readings on 2026-11-27 had road <= 0.06.
        Returns True when the state changed."""
        if ring is None:
            return False
        self.last_t, self.last = t, ring
        road, green = ring
        if road <= self.max_road and green >= self.min_green:
            self.since = self.since if self.since is not None else t
        elif road >= self.on_road or green < self.min_green:
            # Clearly on the road, or cannot tell road from grass (the
            # minimap darkens after nightfall: both read 0) → not off-road.
            # Only "almost no road, lots of grass" keeps it (2026-11-27 dusk: readings were 0/0 yet it stayed stuck
            # "off-road", so openpilot could not engage)
            self.since = None
        new = self.since is not None and t - self.since >= self.hold_s
        changed = new != self.state
        self.state = new
        return changed

    def active(self, t: float) -> bool:
        """Off the road now (readings older than stale_s count as unknown = not off the road)."""
        return self.state and t - self.last_t < self.stale_s
