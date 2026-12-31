#!/usr/bin/env python3
"""Wrong-way detection (driving in the oncoming lane): on US / Leonida roads the yellow line is always on the car's left
(double yellow separating oncoming traffic, left edge line of a divided road). A yellow line on the car's right =
driving in the oncoming lane (or the wrong way into a one-way road).

2026-11-20: at a lane merge openpilot could not see the lane lines (probability < 0.1), followed the end-to-end path across
the double yellow and onto the oncoming lane of a single-lane bridge; oncoming cars all blocked the way, AEB stopped and
went, and an NPC got out, dragged the character out of the car and beat them to death. The model itself has no notion of
"keep right", so it has to be checked separately.

Detection (chase camera frame, processed at 960×540):
- Horizontal top-hat on Lab b* (yellow–blue axis): keeps only thin structures "clearly yellower than their left/right
  neighbors, narrower than 17 px" = yellow road markings. Sunlit asphalt and dry grass are yellowish but come in large
  patches, which the top-hat removes; white lines have b* ≈ 128 and do not get in.
- Connected components: too short (< 40 px) or too fat ones are dropped (flower beds, ego car decals, black-and-yellow
  warning posts); those inside the ego box are dropped.
- Each component's pixels are projected to the ground (chase camera pinhole model) and rotated into the car frame (minimap
  arrow angle = car heading relative to the camera); a line is fitted to points 2–20 m ahead of the car → lateral position
  (left positive) and direction at 6 m ahead of the car. The direction must be roughly parallel to the car heading (< 25°).
Decision: yellow line on the right (< −0.5 m) and none on the left for hold_s seconds → wrong-way. Yellow line on the left
(or no yellow line) for clear_s seconds → cleared. At once when that line was on our left just before (CrossedLine).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class WrongWayConfig:
    scale: float = 0.5  # processing resolution = source × scale
    tophat_px: int = 17  # only yellow structures narrower than this count as markings (at 960 wide)
    th_min: int = 10  # after top-hat, b* must exceed its neighbors by at least this much
    b_min: int = 145  # b* itself must be at least this yellow (128 = neutral)
    min_len_px: float = 40.0  # component bounding-box diagonal at least this long (at 960 wide)
    # component pixels / bounding-box area: a line is a thin slanted strip → small; flowers, decals → large
    max_fill: float = 0.45
    # Points used for the fit (m, relative to the car center): include beside and behind the car; in curves the line
    # ahead is often hidden by our own car or invisible against the light, while the piece beside the car is the
    # clearest (2026-11-20 run 11: looking only ahead, detection
    # came 50 s late, and meanwhile we hit an oncoming van head-on)
    x_range: tuple[float, float] = (-6.0, 20.0)
    x_eval: float = 6.0  # lateral position is measured at this distance
    max_angle_deg: float = 25.0  # yellow line direction must be roughly parallel to the car heading
    side_m: float = 0.5  # |lateral| must exceed this to count as left/right
    # Too far does not count (other roads beside ours, bushes): when wrong-way the center line is 1.3–4.7 m to the right
    # (2026-11-20 recording); bushes at the frame edge in woods were at 7.4 m, stripes on a flatbed trailer bed at 6.2 m
    max_side_m: float = 6.0
    min_pts: int = 25
    # At least this long on the ground (2026-11-20: clumps of sunlit leaves in woods and bushes; some thin but all short)
    min_extent_m: float = 4.0
    max_resid_m: float = 0.25  # lateral RMS residual of the fitted line: markings are straight, bushes are irregular
    split: bool = False  # two lines joined into one spot are read as two (yellow_lines_far)
    # Upright things (trunks, branches, poles) project onto the ground as lines radiating from the point below the camera: a
    # line fitted in camera coordinates that passes this close to the point below the camera → not a ground marking
    # (2026-11-20: thin sunlit trunks in woods were taken as a yellow line on the right)
    min_cam_offset_m: float = 0.7  # trunks about 0 ± 0.4; lane lines right next to the car about 1.0–1.5 (the fit is noisy)
    # Scene tint: median b* of the lit road ≥ tint_b or a* ≥ tint_a (orange sodium lights, sunset) → the whole frame is
    # yellowish and white guardrails and white lines look yellow too → no decision (2026-11-20, on a bridge at night: a
    # white guardrail under sodium lights was taken as a yellow line on the
    # right, and the recovery steered full right toward the guardrail).
    # Measured: sodium lights b* 153–159 / a* 139–141; real wrong-way by day b* 132–147 / a* 129–134
    tint_b: float = 150.0
    tint_a: float = 137.0
    # A yellow line split in two by our own car (the piece beside the car inside the ego box, the piece behind too short):
    # merge segments whose lateral position and angle agree before checking length.
    # A segment inside the ego box counts only when grouped with one outside it (yellow decals or stripes on our own body
    # cannot stand alone) (2026-11-21, the user's assisted drive: double yellow 1.6 m right of the car, the 4.2 m piece
    # in the box was masked out and the 1.9 m piece behind was too short → wrong-way not detected)
    merge_dy_m: float = 0.4
    merge_dang_deg: float = 8.0
    seg_min_pts: int = 15
    seg_min_extent_m: float = 1.0
    hold_s: float = 1.2
    # ... and at least this far driven with it in sight: a car that stands cannot have changed sides. 2026-12-20 (D66): at a red light
    # white lines in yellow lamp light read as a yellow line on the right, the bridge took over from openpilot. In 326 recordings 48 of
    # 153 alarms came without 3 m driven (petrol stations, car parks, queues), the others are not later (median 0.0 s)
    min_drive_m: float = 3.0
    clear_s: float = 2.0  # yellow line on the left for this long → cleared
    # No yellow line at all for this long also clears it (in curves and against the light the line often breaks up, so one
    # miss cannot mean we are back on the right)
    clear_none_s: float = 8.0
    # A yellow line on the right that lies well beyond our own lane, which openpilot sees very clearly, is not the center
    # line: a white lane line lies between us and it (the left edge of an on-ramp merging from the right, a guardrail at night).
    # Such pictures are skipped (no count, no reset). 2026-12-23 (D150): on US-35 a ramp's yellow edge 4.2-5.5 m to the right
    # (our right lane line at 2.1 m, seen at 0.95) disengaged openpilot and braked 56 -> 32 km/h with a car passing on the left.
    # Replay of 412 recordings: removes 2 latches, both false (D150, 11-20 night bridge), delays none. The two real
    # wrong-side latches with the line that far out had lane probabilities <= 0.88 (openpilot itself lost the lane there).
    far_prob: float = 0.9  # both ego lane lines at least this sure
    far_gap_m: float = 1.2  # yellow line at least this far beyond our right lane line
    far_min_rl_m: float = 1.0  # our right lane line at least this far right (not on it)
    op_scale: float = 0.75  # openpilot's lateral distances / ours (D134-D146: 0.72-0.78 for the same yellow line)
    # "None on the left" is checked with a looser line test: yellow paint on our left that the strict test above drops (the
    # diagonal hatch of a left-turn pocket, a median edge 7-10 m out on a wide road) still shows we are right of the centre.
    # 2026-12-23 (D231): low morning sun, our white right lane line read as yellow at 2.1-3.9 m while the real centre line sat
    # clearly on the left (hatch at 7 m, median edge at 9.5 m) → two false latches, 45 s of route following, partly on the grass.
    # Replay of all 34 live latches at the live picture rate (scratch/op10/ww_left_sim.py): removes 9 of 15 false ones (D98 x2,
    # D100 x2, D150, D220, D231 x2, 12-19 09:07 night motorway), delays a 10th by 2.7 s, touches none of the 7 real ones (none
    # had yellow on the left in any right-only picture). Computed only for pictures whose strict lines are all on the right.
    left_relaxed: bool = True
    left_max_angle_deg: float = 45.0
    left_max_side_m: float = 12.0
    left_min_extent_m: float = 2.0
    # A line on the RIGHT must be yellow paint, not white paint in yellow light. White paint and asphalt reflect all colours alike,
    # so under any lamp the line has the colour of the road beside it; yellow paint swallows blue (and some green: under sodium
    # lamps, where nothing is blue, it turns orange). Line / road, in linear light, on the side facing our car (always road there;
    # beyond the line may be grass or a green bicycle lane). White when blue/red AND green/red both stay near those of the road.
    # 2026-12-30 (D396): our own headlights made the white edge line of an unlit road "yellow": two false alarms, onto the grass.
    # 455 recordings (scratch/op10/ww_cal.py), lines on the right of dark roads, labelled by eye: 90 of 94 white ones before false
    # alarms are dropped, 71 of 80 in other drives; of the yellow ones 0 of 54 before real alarms, 2 of 11 in other drives. The same
    # within 3 % for limits 0.45-0.50 / 0.88-0.91, and with the colours the recorder loses put back (blue and red -1.8 of 255).
    # On bright roads (paint_road_max) no white line was read as yellow, and glaring yellow paint gets pale there: not checked.
    paint_check: bool = True
    paint_blue_red: float = 0.45
    paint_green_red: float = 0.90
    paint_road_max: float = 0.10  # green of the road beside the line, linear light (0-1); brighter = day


@dataclass
class YellowLine:
    y_m: float  # lateral position at x_eval ahead of the car (left positive)
    angle_deg: float  # relative to the car heading (left positive)
    n: int
    extent_m: float = 0.0  # length along the car heading
    resid_m: float = 0.0  # lateral RMS residual of the fitted line
    paint: tuple[float, float, float] | None = None  # paint_colour(), only for lines on the right

    @property
    def strong(self) -> bool:
        """A very clear marking: long, many points, very straight. Can be trusted even when openpilot sees no lanes (at
        night, at intersections)."""
        return self.extent_m >= 6.0 and self.n >= 150 and self.resid_m <= 0.12


def yellow_mask(small_bgr: np.ndarray, cfg: WrongWayConfig) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    b = lab[..., 2]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.tophat_px, 1))
    th = cv2.morphologyEx(b, cv2.MORPH_TOPHAT, k)
    return ((th >= cfg.th_min) & (b >= cfg.b_min)).astype(np.uint8)


def scene_tint(bgr: np.ndarray) -> tuple[float, float] | None:
    """Median (b*, a*) of the lit part of the lower-middle of the frame (road); too dark → None."""
    import cv2

    small = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small[150:260, 60:420], cv2.COLOR_BGR2LAB)
    lit = lab[..., 0] > 60
    if int(lit.sum()) < 100:
        return None
    return float(np.median(lab[..., 2][lit])), float(np.median(lab[..., 1][lit]))


def _ground(u: np.ndarray, v: np.ndarray, w: int, h: int, hfov_deg: float, cam_h: float, pitch_deg: float):
    """Source pixels (full-resolution coordinates) → ground points (origin below the camera, X forward, Y left); points
    above the horizon → nan."""
    f = 0.5 * w / math.tan(math.radians(hfov_deg) / 2)
    p = math.radians(pitch_deg)
    s_, c_ = math.sin(p), math.cos(p)
    xr = (u - 0.5 * w) / f
    yr = (v - 0.5 * h) / f
    # Camera coordinates (right, down, forward) → road coordinates
    # (forward, left, up): see the transpose in frames._cam_axes
    dx = -s_ * yr + c_
    dy = -xr
    dz = -c_ * yr - s_
    ok = dz < -1e-3
    t = np.where(ok, cam_h / np.where(ok, -dz, 1.0), np.nan)
    return t * dx, t * dy


_LINEAR = np.array([c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in np.arange(256) / 255.0])
_DARK = 4e-4  # linear light: about the last step above black, keeps ratios of black pictures near 1


def paint_colour(small_bgr: np.ndarray, no_road: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> tuple[float, float, float] | None:
    """The line with the pixels (ys, xs) against the road on its left (see WrongWayConfig.paint_*): (blue/red of the line over that
    of the road, green/red likewise, green of the road in linear light). None: too little road in view.
    no_road: pixels that are not bare road (other yellow pixels such as the second line of a double yellow, cars)."""
    import cv2

    gap, width, reach = 2, 8, 24  # pixels at 960 wide: past the soft edge of a line, then this much road, looked for this far
    line, road = [], []
    on = np.zeros(small_bgr.shape[:2], bool)
    on[ys, xs] = True
    bare = cv2.dilate((on | (no_road > 0)).astype(np.uint8), np.ones((1, 2 * gap + 1), np.uint8)) == 0
    for y in np.unique(ys):
        x = np.nonzero(on[y])[0]
        line.append(_LINEAR[small_bgr[y, x]].mean(0))
        x0 = max(0, x[0] - reach)
        beside = x0 + np.nonzero(bare[y, x0:x[0]])[0][-width:]
        if len(beside) >= 4:
            road.append(np.median(_LINEAR[small_bgr[y, beside]], 0))
    if len(road) < 6:
        return None
    a, b = np.mean(line, 0) + _DARK, np.mean(road, 0) + _DARK
    blue, green, red = a / b
    return float(blue / red), float(green / red), float(b[1] - _DARK)


def white_paint(colour: tuple[float, float, float] | None, cfg: WrongWayConfig) -> bool:
    """White paint in coloured light; colour from paint_colour(). False when it cannot be told (bright road, no road in view)."""
    return (colour is not None and colour[2] < cfg.paint_road_max
            and colour[0] >= cfg.paint_blue_red and colour[1] >= cfg.paint_green_red)


def _two_lines(x: np.ndarray, y: np.ndarray, cfg: WrongWayConfig) -> list[tuple]:
    """Two parallel lines that a cross piece joins into one spot -> [(x, y, slope, offset)] of both; [] if it is not that."""
    k, b = np.polyfit(x, y, 1)
    for _ in range(12):  # two parallel lines: one slope, two offsets
        d = y - k * x
        lo, hi = np.percentile(d, 10), np.percentile(d, 90)
        for _ in range(4):
            up = d > 0.5 * (lo + hi)
            if up.all() or not up.any():
                return []
            lo, hi = float(np.median(d[~up])), float(np.median(d[up]))
        near = np.abs(d - np.where(up, hi, lo)) < 0.5 * (hi - lo) * 0.7
        xc = x - np.where(up, x[up & near].mean() if (up & near).any() else 0.0, x[~up & near].mean() if (~up & near).any() else 0.0)
        yc = y - np.where(up, y[up & near].mean() if (up & near).any() else 0.0, y[~up & near].mean() if (~up & near).any() else 0.0)
        k2 = float((xc[near] * yc[near]).sum() / max(1e-6, (xc[near] ** 2).sum()))
        if abs(k2 - k) < 1e-4:
            break
        k = k2
    out = []
    for side in (up, ~up):
        q = side & near
        if q.sum() < cfg.seg_min_pts or np.ptp(x[q]) < cfg.min_extent_m:
            return []
        ks, bs = np.polyfit(x[q], y[q], 1)
        if float(np.sqrt(np.mean((y[q] - (ks * x[q] + bs)) ** 2))) > cfg.max_resid_m:
            return []
        out.append((x[q], y[q], ks, bs))
    return out if near.mean() > 0.8 else []


def yellow_lines(bgr: np.ndarray, hfov_deg: float, cam_h: float, cam_x: float, pitch_deg: float,
                 ego_rect: tuple[float, float, float, float] | None, arrow_deg: float | None,
                 cfg: WrongWayConfig | None = None, exclude=(), white: list[YellowLine] | None = None) -> list[YellowLine]:
    """Yellow markings in the chase camera frame (car frame). white: gets the lines on the right dropped as white paint (for the log). ego_rect: ego box (normalized x0, y0, x1, y1); arrow_deg: car
    heading relative to the camera (right positive); exclude: boxes of other vehicles/pedestrians (normalized);
    orange-yellow stripes on a vehicle body (the side of a flatbed trailer bed) are not markings."""
    import cv2

    cfg = cfg or WrongWayConfig()
    tint = scene_tint(bgr)
    if tint is not None and (tint[0] >= cfg.tint_b or tint[1] >= cfg.tint_a):
        return []  # the lighting itself is yellow/orange: yellow lines cannot be told apart
    H, W = bgr.shape[:2]
    sw, sh = int(W * cfg.scale), int(H * cfg.scale)
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    m = yellow_mask(small, cfg)
    # Skip everything above the horizon (pitch p: the horizon is f·tan p above the center)
    f_s = 0.5 * sw / math.tan(math.radians(hfov_deg) / 2)
    hz = int(0.5 * sh - f_s * math.tan(math.radians(pitch_deg))) + 4
    m[: max(0, hz)] = 0
    no_road = m.copy()  # for white_paint(): yellow pixels, vehicles and our own car are not the road beside a line
    m[int(sh * 0.80):, : int(sw * 0.20)] = 0  # minimap in the bottom-left corner
    for box in list(exclude):
        x0, y0, x1, y1 = box
        m[max(0, int(y0 * sh)):int(y1 * sh) + 1, max(0, int(x0 * sw)):int(x1 * sw) + 1] = 0
        no_road[max(0, int(y0 * sh)):int(y1 * sh) + 1, max(0, int(x0 * sw)):int(x1 * sw) + 1] = 1
    # Ego box: find components outside and inside the box separately (those inside cannot stand alone; see merge_*)
    inside = np.zeros_like(m)
    if ego_rect is not None:
        x0, y0, x1, y1 = ego_rect
        ys0, ys1 = max(0, int(y0 * sh)), int(y1 * sh) + 1
        xs0, xs1 = max(0, int(x0 * sw)), int(x1 * sw) + 1
        inside[ys0:ys1, xs0:xs1] = m[ys0:ys1, xs0:xs1]
        m[ys0:ys1, xs0:xs1] = 0
        no_road[ys0:ys1, xs0:xs1] = 1
    h_rad = -math.radians(arrow_deg or 0.0)  # car heading (left positive) in camera coordinates
    ch, sh_ = math.cos(h_rad), math.sin(h_rad)
    D = -cam_x  # how many meters the car center is in front of the camera
    segs: list[dict] = []
    for mask, in_ego in ((m, False), (inside, True)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, w, hh, area = stats[i]
            if math.hypot(w, hh) < (0.5 * cfg.min_len_px if in_ego else cfg.min_len_px) or area > cfg.max_fill * w * hh:
                continue
            ys, xs = np.nonzero(lab[y:y + hh, x:x + w] == i)
            u = (xs + x + 0.5) / cfg.scale
            v = (ys + y + 0.5) / cfg.scale
            X, Y = _ground(u, v, W, H, hfov_deg, cam_h, pitch_deg)
            ok = np.isfinite(X)
            X, Y = X[ok], Y[ok]
            if len(X) >= cfg.min_pts and np.ptp(X) > 1.0:
                kc_, bc_ = np.polyfit(X, Y, 1)  # camera coordinates (origin below the camera)
                if abs(bc_) < cfg.min_cam_offset_m:
                    continue  # radiates from below the camera: an upright object
            X = X - D
            xc = ch * X + sh_ * Y  # rotate into the car frame
            yc = -sh_ * X + ch * Y
            sel = (xc >= cfg.x_range[0]) & (xc <= cfg.x_range[1]) & (np.abs(yc) <= cfg.max_side_m + 3)
            if sel.sum() < cfg.seg_min_pts:
                continue
            xs_, ys_ = xc[sel], yc[sel]
            if xs_.max() - xs_.min() < cfg.seg_min_extent_m:
                continue
            k, b0 = np.polyfit(xs_, ys_, 1)
            parts = [(xs_, ys_, k, b0)]
            if float(np.sqrt(np.mean((ys_ - (k * xs_ + b0)) ** 2))) > cfg.max_resid_m:
                parts = _two_lines(xs_, ys_, cfg) if cfg.split else []  # not a straight line (bushes, leaves)
            for xs_, ys_, k, b0 in parts:
                ang = math.degrees(math.atan(k))
                if abs(ang) > cfg.max_angle_deg:
                    continue
                segs.append({"x": xs_, "y": ys_, "y_e": float(k * cfg.x_eval + b0), "ang": ang, "in_ego": in_ego,
                             "px": (ys + y, xs + x)})
    # Merge segments of the same line (lateral position and angle agree)
    groups: list[list[dict]] = []
    for sg in sorted(segs, key=lambda q: -len(q["x"])):
        for g in groups:
            if abs(g[0]["y_e"] - sg["y_e"]) < cfg.merge_dy_m and abs(g[0]["ang"] - sg["ang"]) < cfg.merge_dang_deg:
                g.append(sg)
                break
        else:
            groups.append([sg])
    out: list[YellowLine] = []
    for g in groups:
        if all(q["in_ego"] for q in g):
            continue  # only inside the ego box: may be yellow on our own body
        xs_ = np.concatenate([q["x"] for q in g])
        ys_ = np.concatenate([q["y"] for q in g])
        if len(xs_) < cfg.min_pts:
            continue
        ext = float(xs_.max() - xs_.min())
        if ext < cfg.min_extent_m:  # too short (a transverse stop line, a bit of a crosswalk, bushes)
            continue
        k, b0 = np.polyfit(xs_, ys_, 1)
        resid = float(np.sqrt(np.mean((ys_ - (k * xs_ + b0)) ** 2)))
        if resid > cfg.max_resid_m:
            continue
        ang = math.degrees(math.atan(k))
        if abs(ang) > cfg.max_angle_deg:
            continue
        yv = float(k * cfg.x_eval + b0)
        if abs(yv) > cfg.max_side_m:
            continue
        paint = None
        if cfg.paint_check and yv < -cfg.side_m:
            px = [q["px"] for q in g if not q["in_ego"]]
            paint = paint_colour(small, no_road, np.concatenate([q[0] for q in px]), np.concatenate([q[1] for q in px]))
            if white_paint(paint, cfg):
                if white is not None:
                    white.append(YellowLine(yv, ang, len(xs_), ext, resid, paint))
                continue
        out.append(YellowLine(yv, ang, len(xs_), ext, resid, paint))
    return out


DIM_ROAD_L = 110.0  # road brightness (median Lab L) by day: darker pictures are brightened to this
DIM_MAX_GAIN = 3.5


def yellow_lines_dim(bgr: np.ndarray, *args, cfg: WrongWayConfig | None = None, exclude=()) -> list[YellowLine]:
    """yellow_lines() for dusk, low sun and shade: the picture is brightened first and the colour limits are a little lower.

    The limits are differences in colour, and those shrink with the light. 2026-12-20, D50: after sunset openpilot drove into
    the oncoming lanes, the yellow line on the right was plain to see and not found once in 8 s. 50 recordings (1.5 h): on
    dark roads a line is found in 56 % of the pictures instead of 15 %.
    Only as ONE OF TWO signs (supervisor.YellowAndLine): alone it would also take grass edges, guard rails and white
    lines under orange lamps for yellow lines (11 of 20 additional wrong-side alarms were false)."""
    import cv2

    small = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_AREA)[150:260, 60:420]
    road = float(np.median(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0]))
    gain = min(DIM_MAX_GAIN, max(1.0, DIM_ROAD_L / max(road, 5.0)))
    c = cfg or WrongWayConfig()
    c = replace(c, th_min=min(c.th_min, 8), b_min=min(c.b_min, 141), tint_b=999.0, tint_a=999.0, paint_check=False)
    return yellow_lines(cv2.convertScaleAbs(bgr, alpha=gain) if gain > 1.02 else bgr, *args, c, exclude=exclude)


def yellow_lines_far(bgr: np.ndarray, *args, cfg: WrongWayConfig | None = None, exclude=()) -> list[YellowLine]:
    """yellow_lines() up to 50 m ahead: the center line of the road beyond a junction, which our own path may be heading left of.

    2026-12-31, D423: a green light, beyond it the road went on 2 m further right. The yellow line there was in sight all the
    time and not read once: beyond 20 m, straight ahead (taken for something upright), small, and joined to a second one by
    cross pieces. openpilot drove straight on, nose to nose with the waiting cars. Only as one of two signs, as yellow_lines_dim."""
    c = cfg or WrongWayConfig()
    c = replace(c, x_range=(c.x_range[0], 50.0), min_cam_offset_m=0.0, max_fill=0.6, min_len_px=25.0, split=True)
    return yellow_lines(bgr, *args, c, exclude=exclude)


def yellow_left_relaxed(bgr: np.ndarray, *args, cfg: WrongWayConfig | None = None, exclude=()) -> list[YellowLine]:
    """Yellow paint on our LEFT by the looser line test (WrongWayConfig.left_*): only to veto "yellow line on the right only".
    Same arguments as yellow_lines(). The scene tint gate is off here: it already stopped the strict test when it applies."""
    c = cfg or WrongWayConfig()
    rc = replace(c, max_angle_deg=c.left_max_angle_deg, max_side_m=c.left_max_side_m, min_extent_m=c.left_min_extent_m,
                 tint_b=999.0, tint_a=999.0)
    return [ln for ln in yellow_lines(bgr, *args, rc, exclude=exclude) if ln.y_m > c.side_m]


@dataclass
class _Track:
    """One yellow line followed by its place and by the angle between it and our heading (Kalman filter with two states)."""
    y: float  # metres to our left
    a: float  # variances: of y, of both, of the angle
    seen: float
    t: float
    angle: float = 0.0  # our heading against the line (rad, left positive): y shrinks by speed x angle
    b: float = 0.0
    d: float = 0.12 ** 2
    left_t: float = -1e9  # when it was last read clearly on our left
    right: int = 0  # readings clearly on our right since then
    dist: float = 0.0  # metres driven since the last reading
    n: int = 1

    def move(self, now: float, v: float, yaw: float, bend: float) -> None:
        dt, self.t = now - self.t, now
        f = -v * dt
        self.y += f * (self.angle + 0.5 * yaw * dt)
        self.angle += yaw * dt
        self.a, self.b = self.a + 2 * f * self.b + f * f * self.d + 0.0025 * dt, self.b + f * self.d
        self.d += (bend * v) ** 2 * dt
        self.dist += v * dt

    def read(self, now: float, y: float, var: float) -> None:
        e, s = y - self.y, self.a + var
        k1, k2 = self.a / s, self.b / s
        self.y, self.angle = self.y + k1 * e, self.angle + k2 * e
        self.d, self.b, self.a = self.d - k2 * self.b, self.b * (1 - k1), self.a * (1 - k1)
        self.seen, self.dist, self.n = now, 0.0, self.n + 1


@dataclass
class CrossedLine:
    """The same yellow line first on our left and then on our right: we drove over it, no need to wait and see.

    While the car is over the line, its own body hides it, and beyond it the line is read with gaps; every gap started the
    1.2 s of WrongWay again. 2026-12-31, D425: 3.7 m on the left, 2.6 s nothing, 2.4 m on the right with gaps, never
    reported, into the path of a lorry. Read again from 501 live recordings: 12 hits, and every time the car really had
    crossed the line; WrongWay alone found 6 of these, 0.6 to 6.7 s later. (In 2 of the 12 there was yellow on the left as
    well; as before nothing is done then, a turn lane in the middle looks the same.) In 21 places one line went out of sight on the
    left and ANOTHER one appeared on the right: no hit (scratch/op10/yc_track.py)."""
    side_m: float = 0.7
    sigma_m: float = 0.25  # of one reading
    gate: float = 2.5  # a reading belongs to a line within this many standard deviations ...
    spread_m: float = 2.75  # ... and this many metres of where the line should be by now
    max_sd_m: float = 3.0  # less sure than this where it is: forgotten
    max_gap_s: float = 4.0
    max_gap_m: float = 45.0
    bend: float = 0.006  # the road's own bend is not known (1/m per sqrt(s))
    left_s: float = 8.0  # it was on our left at most this long ago
    need: int = 2  # readings on the right
    _tracks: list[_Track] = field(default_factory=list)
    _t: float | None = None

    def update(self, now: float, ys: list[float], v: float, yaw: float, driving: bool = True) -> bool:
        """ys: yellow lines of this picture, metres to the left; yaw: rate, left positive; driving: openpilot drives."""
        if self._t is not None and now - self._t > 1.0:
            self._tracks.clear()
        self._t, hit = now, False
        for q in self._tracks:
            q.move(now, max(0.0, v), yaw, self.bend)
        self._tracks = [q for q in self._tracks if now - q.seen <= self.max_gap_s and q.dist <= self.max_gap_m
                        and q.a < self.max_sd_m ** 2]
        free, var = list(ys), self.sigma_m ** 2
        for q in sorted(self._tracks, key=lambda q: -q.n):
            y = min(free, key=lambda y, q=q: abs(y - q.y), default=None)
            if y is None or abs(y - q.y) > min(self.gate * math.sqrt(q.a + var), self.spread_m):
                continue
            free.remove(y)
            q.read(now, y, var)
            if y > self.side_m:
                q.left_t, q.right = now, 0
            elif y < -self.side_m:
                q.right += 1
                hit = hit or (driving and v > 1.0 and q.right >= self.need and q.y < -self.side_m
                              and now - q.left_t < self.left_s)
        self._tracks += [_Track(y, var, now, now, left_t=now if y > self.side_m else -1e9) for y in free]
        return hit


@dataclass
class WrongWay:
    cfg: WrongWayConfig = field(default_factory=WrongWayConfig)
    active: bool = False
    since: float | None = None  # when the yellow line on the right (none on the left) started
    driven: float = 0.0  # metres driven since then
    t_prev: float | None = None
    ok_since: float | None = None
    ok_kind: str = ""  # whether ok_since started as left/both or none (they need different clear times)
    last: str = "none"  # left / right / both / on / none (this frame)
    crossing: CrossedLine = field(default_factory=CrossedLine)
    crossed_t: float = -1e9  # when we were last seen to drive over the line

    def confirm(self) -> None:
        """Wrong side, confirmed elsewhere (supervisor.YellowAndLine); cleared as usual."""
        self.active, self.ok_since = True, None

    def restart(self) -> None:
        """Forget a wrong-side state built up while openpilot was not driving (route following through a junction,
        standing): it must be seen again, hold_s of right-only pictures (2026-12-24, D279; see run.py)."""
        self.active, self.since, self.ok_since, self.driven = False, None, None, 0.0

    def beyond_our_lane(self, lines: list[YellowLine], lane: tuple[float, float] | None) -> bool:
        """Every yellow line is on the right and well beyond our own lane's right line, which openpilot sees very clearly.
        lane = (openpilot's right ego lane line at the car, metres right positive; min probability of the two ego lines)."""
        c = self.cfg
        if lane is None or not lines:
            return False
        rl, prob = lane
        if prob < c.far_prob or rl < c.far_min_rl_m or any(ln.y_m >= -c.side_m for ln in lines):
            return False
        return min(-ln.y_m for ln in lines) - rl / c.op_scale > c.far_gap_m

    def update(self, now: float, lines: list[YellowLine], v: float | None = None,
               lane: tuple[float, float] | None = None, yaw: float | None = None, driving: bool = True) -> bool:
        """v: our speed (m/s); None = not known, then the time alone decides. lane: see beyond_our_lane. yaw, driving: see
        CrossedLine; None = not known, then it is not used."""
        c = self.cfg
        crossed = v is not None and yaw is not None and self.crossing.update(now, [ln.y_m for ln in lines], v, yaw, driving)
        if self.beyond_our_lane(lines, lane):
            self.last = "far"  # neither counts nor resets
            return self.active
        dt = 0.0 if self.t_prev is None else min(0.5, max(0.0, now - self.t_prev))
        self.t_prev = now
        left = any(ln.y_m > c.side_m for ln in lines)
        right = any(ln.y_m < -c.side_m for ln in lines)
        on = any(abs(ln.y_m) <= c.side_m for ln in lines)
        self.last = "both" if (left and right) else "left" if left else "right" if right else "on" if on else "none"
        if right and not left:
            if self.since is None:
                self.since, self.driven = now, 0.0
            else:
                self.driven += max(0.0, v or 0.0) * dt
            self.ok_since = None
            if crossed:
                self.active, self.crossed_t = True, now
            if not self.active and now - self.since >= c.hold_s and (v is None or self.driven >= c.min_drive_m):
                self.active = True
        else:
            self.since = None
            if self.last in ("left", "none", "both"):
                if self.ok_since is None or self.last != self.ok_kind:
                    self.ok_since, self.ok_kind = now, self.last
                need = c.clear_none_s if self.last == "none" else c.clear_s
                if self.active and now - self.ok_since >= need:
                    self.active = False
        return self.active


def left_line_is_yellow(lines: list[YellowLine], max_m: float = 5.0) -> bool:
    """The line immediately to our left is yellow (double yellow / left edge of a divided road) → the left is not a
    same-direction lane: no lane change to the left."""
    return any(0.3 < ln.y_m < max_m for ln in lines)


@dataclass
class LeftYellow:
    """Was the line on our left yellow a moment ago? For the lane change to the left ("keep left").

    2026-12-20 (D47): the car was in the leftmost lane, the yellow line 2 m to the left was missed in one single picture
    and that was enough to start a lane change; the car then drove on the yellow line, which did not count as "on the
    left" either, so a second one followed. Of 13 such lane changes in all recordings 12 had no lane to go to.
    So the line is remembered for hold_s, and a line under the car counts as well. 3 s: while the line is still there it is
    missed for more than 2 s 2.2 times a minute, for more than 3 s 1.4 times; the one past lane change that was right
    although yellow had been seen before came 3.75 s after it."""
    hold_s: float = 3.0
    min_m: float = -0.5  # a little to the right of the middle of the car: we are on the line
    max_m: float = 5.0
    seen_t: float = -1e9

    def update(self, now: float, t_lines: float, lines: list[YellowLine]) -> bool:
        """t_lines: when `lines` were measured (the same measurement may be passed many times)."""
        if any(self.min_m < ln.y_m < self.max_m for ln in lines):
            self.seen_t = max(self.seen_t, t_lines)
        return now - self.seen_t < self.hold_s


def with_far(near: list[YellowLine], far: list[YellowLine], same_m: float = 0.5) -> list[YellowLine]:
    """Both readings together, a line read twice only once (the nearer reading)."""
    return near + [q for q in far if all(abs(q.y_m - p.y_m) > same_m for p in near)]


def recovery_path(lines: list[YellowLine], offset_m: float = 1.9, x_eval: float = 6.0,
                  x_max: float = 25.0, near_m: float = 4.5, stray_m: float = 1.5) -> np.ndarray | None:
    """Path back to the correct lane when wrong-way (car frame, x forward, y left): the yellow line (center line) shifted
    right by half a lane. While crossing, the yellow line moves from the right to under the car and then to the left; the
    path updates with it and ends offset_m right of the yellow line.
    Never leads to the left: that is the side we have to get away from. 2026-12-20, D50 read again: one stray line 5.7 m to the
    left gave a path 3-7 m to the left, into the oncoming cars, and of [-2.2, 1.3] the nearer, left one was taken."""
    right = [q for q in lines if -near_m <= q.y_m < -0.5]  # still to be crossed: these first
    ln = min(right or lines, key=lambda q: abs(q.y_m), default=None)
    if ln is None or ln.y_m > offset_m + stray_m:
        return None  # nothing, or a line too far to the left to be the one we just crossed: the GPS line has to do
    k = math.tan(math.radians(ln.angle_deg))
    xs = np.arange(1.0, x_max + 0.01, 1.0)
    ys = min(ln.y_m - offset_m, 0.0) + k * (xs - x_eval)
    return np.vstack([[[0.0, 0.0]], np.stack([xs, ys], axis=1)])
