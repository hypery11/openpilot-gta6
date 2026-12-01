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
(or no yellow line) for clear_s seconds → cleared.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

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
    clear_s: float = 2.0  # yellow line on the left for this long → cleared
    # No yellow line at all for this long also clears it (in curves and against the light the line often breaks up, so one
    # miss cannot mean we are back on the right)
    clear_none_s: float = 8.0


@dataclass
class YellowLine:
    y_m: float  # lateral position at x_eval ahead of the car (left positive)
    angle_deg: float  # relative to the car heading (left positive)
    n: int
    extent_m: float = 0.0  # length along the car heading
    resid_m: float = 0.0  # lateral RMS residual of the fitted line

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


def yellow_lines(bgr: np.ndarray, hfov_deg: float, cam_h: float, cam_x: float, pitch_deg: float,
                 ego_rect: tuple[float, float, float, float] | None, arrow_deg: float | None,
                 cfg: WrongWayConfig | None = None, exclude=()) -> list[YellowLine]:
    """Yellow markings in the chase camera frame (car frame). ego_rect: ego box (normalized x0, y0, x1, y1); arrow_deg: car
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
    m[int(sh * 0.80):, : int(sw * 0.20)] = 0  # minimap in the bottom-left corner
    for box in list(exclude):
        x0, y0, x1, y1 = box
        m[max(0, int(y0 * sh)):int(y1 * sh) + 1, max(0, int(x0 * sw)):int(x1 * sw) + 1] = 0
    # Ego box: find components outside and inside the box separately (those inside cannot stand alone; see merge_*)
    inside = np.zeros_like(m)
    if ego_rect is not None:
        x0, y0, x1, y1 = ego_rect
        ys0, ys1 = max(0, int(y0 * sh)), int(y1 * sh) + 1
        xs0, xs1 = max(0, int(x0 * sw)), int(x1 * sw) + 1
        inside[ys0:ys1, xs0:xs1] = m[ys0:ys1, xs0:xs1]
        m[ys0:ys1, xs0:xs1] = 0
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
            if float(np.sqrt(np.mean((ys_ - (k * xs_ + b0)) ** 2))) > cfg.max_resid_m:
                continue  # not a straight line (bushes, leaves)
            ang = math.degrees(math.atan(k))
            if abs(ang) > cfg.max_angle_deg:
                continue
            segs.append({"x": xs_, "y": ys_, "y_e": float(k * cfg.x_eval + b0), "ang": ang, "in_ego": in_ego})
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
        out.append(YellowLine(yv, ang, len(xs_), ext, resid))
    return out


@dataclass
class WrongWay:
    cfg: WrongWayConfig = field(default_factory=WrongWayConfig)
    active: bool = False
    since: float | None = None  # when the yellow line on the right (none on the left) started
    ok_since: float | None = None
    ok_kind: str = ""  # whether ok_since started as left/both or none (they need different clear times)
    last: str = "none"  # left / right / both / on / none (this frame)

    def update(self, now: float, lines: list[YellowLine]) -> bool:
        c = self.cfg
        left = any(ln.y_m > c.side_m for ln in lines)
        right = any(ln.y_m < -c.side_m for ln in lines)
        on = any(abs(ln.y_m) <= c.side_m for ln in lines)
        self.last = "both" if (left and right) else "left" if left else "right" if right else "on" if on else "none"
        if right and not left:
            if self.since is None:
                self.since = now
            self.ok_since = None
            if not self.active and now - self.since >= c.hold_s:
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


def recovery_path(lines: list[YellowLine], offset_m: float = 1.9, x_eval: float = 6.0,
                  x_max: float = 25.0) -> np.ndarray | None:
    """Path back to the correct lane when wrong-way (car frame, x forward, y left): the yellow line nearest the car (center
    line) shifted right by half a lane. While crossing, the yellow line moves from the right to under the car and then
    to the left; the path updates with it and ends offset_m right of the yellow line."""
    if not lines:
        return None
    ln = min(lines, key=lambda q: abs(q.y_m))
    k = math.tan(math.radians(ln.angle_deg))
    xs = np.arange(1.0, x_max + 0.01, 1.0)
    ys = ln.y_m + k * (xs - x_eval) - offset_m
    return np.vstack([[[0.0, 0.0]], np.stack([xs, ys], axis=1)])
