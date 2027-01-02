"""Is a red traffic light in sight while the car stands? Used only to decide whether route following may drive on from a place
where openpilot has stopped: it follows the GPS line and knows nothing about lights.

2026-12-20 (D79): openpilot stopped at a red light, saw no lane lines inside the junction, was disengaged for that, and route
following drove through the red light. By day such a lamp is about 10 x 8 px of a 1920 px picture. The large detector finds the
light around it in the whole picture (red_signal). The small one does not: the colour proposes and it confirms on an enlarged
piece around the lamp (red_light), which takes two of three tower lamps, tail lights and signs for a light."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

TOP, BOTTOM = 0.02, 0.50  # the lamps hang above the road: part of the picture height that is searched
SIZES = ((480, 288), (240, 144))  # pieces around a lamp (px at 1920 wide), enlarged by the detector to 640
MAX_LAMPS = 12
# At night a lamp close enough to matter glows: 8 px and more. Smaller ones are warning lamps on far towers: 2026-12-20, D84 stood
# 115 s on an empty road before them. By day small ones are real (4-6 px). 121 stops since 12-19 looked at: median brightness of
# the searched part at most 30 at night, 39 and more by day.
DARK = 34.0
MIN_PX, MIN_PX_DARK = 4, 7
HEALTH_BAR = (340, 70)  # px at 1920 wide, upper left corner: red, taken for a light on 2026-12-19
# 2026-12-20, 17 stops looked at by eye, 5 pictures each: red lights 0.14-0.63 (21 of 25 pictures), no light by day always 0.
# At night aircraft warning lamps, red hands for pedestrians and tail lights count as well: then it only waits longer.
MIN_CONF = 0.14
# The large detector's own lights in the whole picture, a red lamp inside. 2027-01-02, D178-D440: 96 holds labelled by eye without seeing
# a score, and 62 older stands, a picture every 0.5 s: seconds held for no light 960 -> 674, and no real one held shorter (at 0.12 a
# light behind a bus is lost, D211). Looking a second time at an enlarged piece: no better at the same safety.
LIGHT_CONF = 0.10
EVERY_S = 0.5  # only while the car stands or comes up to a turn; the limits above were measured at this rate: more looks, more mistakes
SAME_PX = 8.0  # px at 1920 wide: a recognised lamp in a standing car's picture stays this close to its place
# Rejected 2026-12-21: dropping a lamp 8 s after YOLO last confirmed it (D104: a building lamp and a light that had turned green
# held the car 60 s and 57 s). In its first live test (D107) a real red at night was confirmed only now and then (0.10-0.20
# against MIN_CONF) and not at all for the last 8.5 s, and route following crossed the junction at red. A lamp that is still lit
# keeps counting; a false hold costs at most RedHold's 60 s.
LIGHT_M = 40.0  # this close to a turn; 2026-12-20 (D82): found in all 19 pictures from 23 m on until it left the top


def lamps(bgr: np.ndarray, most: int = MAX_LAMPS) -> list[tuple[float, float, float, float]]:
    """Small, compact, saturated red spots in the upper half: x, y, width, height in pixels, the reddest first."""
    h, w = bgr.shape[:2]
    s = w / 1920.0
    y0 = int(TOP * h)
    q = cv2.cvtColor(bgr[y0:int(BOTTOM * h)], cv2.COLOR_BGR2HSV)
    m = (((q[..., 0] < 9) | (q[..., 0] > 168)) & (q[..., 1] > 90) & (q[..., 2] > 110)).astype(np.uint8)
    lo = s * (MIN_PX_DARK if float(np.median(q[::4, ::4, 2])) < DARK else MIN_PX)
    # A near lamp at night is overexposed: a white core in a red ring, red on only 33-45 % of its box. 2026-12-20, D85: the light
    # straight ahead was never looked at for this (YOLO: 0.40), and the car turned left on red
    white = (q[..., 1] <= 90) & (q[..., 2] > 200)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for x, y, bw, bh, a in st[1:n]:
        if x < HEALTH_BAR[0] * s and y + y0 < HEALTH_BAR[1] * s:
            continue
        if lo <= bw <= 34 * s and lo <= bh <= 34 * s and 0.45 < bw / bh < 2.2 and (
                a > 0.45 * bw * bh or a > 0.2 * bw * bh and a + white[y:y + bh, x:x + bw].sum() > 0.45 * bw * bh):
            out.append((float(a), (float(x), float(y + y0), float(bw), float(bh))))
    return [b for _, b in sorted(out, reverse=True)[:most]]


def still_red(bgr: np.ndarray, lamp: tuple[float, float, float, float]) -> bool:
    """Is the spot that was recognised as a red light still lit? For a standing car only: the camera does not move then.

    2026-12-20, D85: standing at red lights at night, YOLO missed the lamp for 3-4 s at a time, and the car drove off twice. By day
    lamps() loses a lamp with a pale core from picture to picture, signal_lamps() does not (D376)."""
    s = bgr.shape[1] / 1920.0
    x, y, w, h = lamp
    return any(abs(a + c / 2 - x - w / 2) < SAME_PX * s and abs(b + d / 2 - y - h / 2) < SAME_PX * s and 0.5 < c / w < 2.0 and 0.5 < d / h < 2.0
               for a, b, c, d in _red_spots(bgr))


def _red_spots(bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
    return lamps(bgr, 200) + signal_lamps(bgr)[0]


def find_red(bgr: np.ndarray, det) -> tuple[float, tuple[float, float, float, float] | None]:
    """Confidence and lamp of a red light; no lamp: none that counts. bgr: the picture det (ObjectDetector) has just looked at."""
    conf, lamp = red_signal(bgr, det.lights()) if det.large else red_light(bgr, det.detect_lights)
    return conf, lamp if conf >= (LIGHT_CONF if det.large else MIN_CONF) else None


def red_signal(bgr: np.ndarray, lights) -> tuple[float, tuple[float, float, float, float] | None]:
    """The surest of these traffic lights (detections in the whole picture) with a red lamp in it, and the lamp."""
    r = 3.0 * bgr.shape[1] / 1920.0
    spots = _red_spots(bgr) if lights else []
    for d in sorted(lights, key=lambda d: -float(d.conf)):
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        for z in spots:
            if x0 - r <= _mid(z)[0] <= x1 + r and y0 - r <= _mid(z)[1] <= y1 + r:
                return float(d.conf), z
    return 0.0, None


def red_light(bgr: np.ndarray, detect) -> tuple[float, tuple[float, float, float, float] | None]:
    """With the small detector: highest confidence for "traffic light" around a red lamp, and the lamp. detect(picture) -> detections."""
    h, w = bgr.shape[:2]
    best: tuple[float, tuple[float, float, float, float] | None] = (0.0, None)
    for lamp in lamps(bgr):
        x, y, bw, bh = lamp
        cx, cy = x + bw / 2, y + bh / 2
        for pw, ph in SIZES:
            pw, ph = int(pw * w / 1920), int(ph * w / 1920)
            x0, y0 = int(np.clip(cx - pw / 2, 0, w - pw)), int(np.clip(cy - ph / 2, 0, h - ph))
            for d in detect(bgr[y0:y0 + ph, x0:x0 + pw].copy()):
                a0, b0, a1, b1 = (float(v) for v in d.xyxy)
                if (d.name == "traffic light" and a0 - 2 <= cx - x0 <= a1 + 2 and b0 - 2 <= cy - y0 <= b1 + 2
                        and a1 - a0 < 0.8 * pw and float(d.conf) > best[0]):
                    best = (float(d.conf), lamp)
    return best


def signal_lamps(bgr: np.ndarray) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Lit red and lit green lamps in the upper half: x, y, width, height in pixels.

    Not the same as lamps(): by day the core is overexposed (cream, not white) and only a thin, broken ring keeps the colour, so
    the pieces of the ring are joined first. D89: 8 x 8 px, found by lamps() as two pieces of 8 x 4 or not at all."""
    h, w = bgr.shape[:2]
    s = w / 1920.0
    y0 = int(TOP * h)
    q = cv2.cvtColor(bgr[y0:int(BOTTOM * h)], cv2.COLOR_BGR2HSV)
    hue, sat, val = q[..., 0], q[..., 1], q[..., 2]
    bright = val > 200
    kernel = np.ones((max(3, round(5 * s)),) * 2, np.uint8)
    out = []
    for m in (((hue < 9) | (hue > 168)) & (sat > 90) & (val > 110), (hue > 45) & (hue < 98) & (sat > 60) & (val > 100)):
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kernel))
        found = []
        for x, y, bw, bh, _a in st[1:n]:
            if not (4 * s <= bw <= 34 * s and 4 * s <= bh <= 34 * s and 0.5 < bw / bh < 2.0):
                continue
            if x < HEALTH_BAR[0] * s and y + y0 < HEALTH_BAR[1] * s:
                continue
            z = np.s_[y:y + bh, x:x + bw]
            if bright[z].any() and int((m[z] | bright[z]).sum()) > 0.45 * bw * bh:
                found.append((float(x), float(y + y0), float(bw), float(bh)))
        out.append(found)
    return out[0], out[1]


class GreenLight:
    """Is our own traffic light green? Then a red lamp beside it (a pedestrian's red hand, the cross street) must not hold the car.

    2026-12-20, D89: a red hand held the car through two green phases of 11 s, and the 60 s limit let it go 3 s after the light had
    turned red again, in front of a crossing truck. D88 stood 57 s and D85 53 s at a light that was green all the time. A green lamp
    alone is no sign (D85: the pin of the destination at a red light), nor are cars that drive around us (4 of 13 turned right on
    red). Two signs, both for a standing car, whose camera does not move:
    - change: a red lamp goes out and in the same housing a green one comes on that was not there;
    - pair: two equal green lamps at the same height, in every picture, and no red one at that height.
    412 stands of 12-19 and 12-20, every find looked at: 16 changes and 18 pairs, all of them our own light and green."""

    old_n = 3  # pictures before the change, EVERY_S apart
    gap_s = 2.0  # no picture for this long: start over
    same_px = 4.0  # px at 1920 wide: a lamp stays this close to its place
    side_px, low_px = 500.0, 360.0  # from the middle / from the top: other directions hang at the side, the next junction lower
    pair_px = (7.0, 22.0)  # size; larger: sky between leaves
    change_s = 8.0  # so long no red lamp counts (green lasted 11 s in D89)
    pair_s = 1.5  # only as long as it is seen: it goes out when the light turns amber

    def __init__(self) -> None:
        self._seen: deque = deque(maxlen=self.old_n + 2)

    def update(self, t: float, bgr: np.ndarray) -> float:
        """Seconds from now on in which red lamps do not count; 0 = nothing is known."""
        k = 1920.0 / bgr.shape[1]
        return self.step(t, *([tuple(v * k for v in z) for z in found] for found in signal_lamps(bgr)))

    def step(self, t: float, reds, greens) -> float:
        """The same with the lamps of signal_lamps() in px at 1920 wide."""
        if self._seen and t - self._seen[-1][0] > self.gap_s:
            self._seen.clear()
        ours = [[z for z in found if abs(_mid(z)[0] - 960.0) < self.side_px and _mid(z)[1] < self.low_px] for found in (reds, greens)]
        self._seen.append((t, *ours))
        seen = list(self._seen)
        if len(seen) == self.old_n + 2 and self._changed(seen[:self.old_n], seen[self.old_n:]):
            self._seen.clear()
            return self.change_s
        last = [self._pair(*q[1:]) for q in seen[-3:]]
        if len(last) == 3 and all(last) and all(_near([p[0]], last[-1][0], 6.0) for p in last):
            return self.pair_s
        return 0.0

    def _changed(self, old, new) -> bool:
        r = self.same_px
        for red in {z for q in old for z in q[1]}:
            if sum(_near(q[1], red, r) for q in old) < 2 or any(_near(q[1], red, r) for q in new):
                continue
            for green in new[0][2]:
                if _one_housing(red, green) and _near(new[1][2], green, r) and not any(_near(q[2], green, r) for q in old):
                    return True
        return False

    def _pair(self, reds, greens):
        lit = sorted(g for g in greens if self.pair_px[0] <= max(g[2:]) <= self.pair_px[1])
        best = None
        for i, a in enumerate(lit):
            for b in lit[i + 1:]:
                k, y = max(*a[2:], *b[2:]), (_mid(a)[1] + _mid(b)[1]) / 2
                if not (4 * k < _mid(b)[0] - _mid(a)[0] < 400 and abs(_mid(b)[1] - _mid(a)[1]) <= 6 and 0.6 < max(a[2:]) / max(b[2:]) < 1.6):
                    continue
                if any(abs(_mid(r)[1] - y) <= 12 and max(r[2:]) >= 0.5 * k for r in reds):
                    continue  # red for one of the lanes
                if best is None or k > best[2]:
                    best = (a, b, k)
        return best


def _mid(z) -> tuple[float, float]:
    return z[0] + z[2] / 2, z[1] + z[3] / 2


def _near(boxes, z, r: float) -> bool:
    x, y = _mid(z)
    return any(abs(_mid(b)[0] - x) <= r and abs(_mid(b)[1] - y) <= r for b in boxes)


def _one_housing(red, green) -> bool:
    """Beside each other (red on the left) or below each other, as the lamps of one signal."""
    k = max(red[2], red[3], green[2], green[3])
    dx, dy = _mid(green)[0] - _mid(red)[0], _mid(green)[1] - _mid(red)[1]
    return ((1.2 * k <= dx <= 5 * k and abs(dy) <= 0.6 * k or 1.2 * k <= dy <= 5 * k and abs(dx) <= 0.6 * k)
            and 0.5 < green[2] / red[2] < 2 and 0.5 < green[3] / red[3] < 2)
