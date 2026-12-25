"""Minimap GPS route -> heading error, turn ahead, and the route polyline in ego coordinates (modeled on ETS2LA NavigationDetection).

Pipeline: crop the minimap ROI -> HSV color threshold -> morphology (open, close) -> take the connected component closest to the player arrow
(nearby components cut apart by icons are merged in) -> thin it (Zhang-Suen) and trace the route along the skeleton from the arrow
(row-by-row scan when cv2.ximgproc is unavailable) -> smooth and resample by arc length into a polyline in meters -> compute the outputs.

All geometry settings use normalized coordinates; tune them against the real picture with tools/minimap_tune.py and save to configs/.
Defaults match the simulator HUD (docs/ARCHITECTURE.md); the GTA6 values are in configs/minimap_gta6.json.

Output conventions: ego coordinates x forward, y left (meters); angles and curvature positive for left turns.
"""

from __future__ import annotations

import json
import math
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from opgta6.vision.subtitles import route_coloured, subtitle_boxes

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "minimap.json"

# OpenCV HSV: H 0..179, S 0..255, V 0..255. Each row [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi]; h_lo > h_hi means the hue wraps around 0.
COLOR_PRESETS: dict[str, list[list[int]]] = {
    # Simulator / GTA6 (reportedly pink): RGB(255, 64, 200) -> H≈159, S≈191, V=255
    "gta6_pink": [[146, 70, 110, 174, 255, 255]],
    # GTA V player-set waypoint route (purple, about RGB(164, 76, 242)) -> H≈136
    "gtav_purple": [[122, 70, 100, 148, 255, 255]],
    # GTA V mission route (yellow, about RGB(240, 200, 80)) -> H≈22
    "gtav_yellow": [[13, 90, 120, 34, 255, 255]],
}


# ====================================================================== settings
@dataclass
class MinimapConfig:
    # --- geometry ---
    roi: tuple[float, float, float, float] = (0.015, 0.73, 0.175, 0.97)  # minimap rectangle (normalized x0, y0, x1, y1)
    arrow_xy: tuple[float, float] = (0.5, 0.62)  # normalized position of the player arrow within the ROI
    heading_up: bool = True  # True: minimap rotates with the car (up = forward); False: north up, arrow direction must be detected
    corner_radius_frac: float = 0.06  # ROI corner radius / ROI short side (pixels outside the corners are ignored; simulator 0.014·H ≈ 0.058)
    # --- color ---
    color_preset: str = "gta6_pink"
    hsv_ranges: list[list[int]] = field(default_factory=list)  # empty = use color_preset
    # --- scale ---
    m_per_px: float = 1.5  # meters per minimap pixel on a picture ref_height tall
    ref_height: int = 720
    route_width_frac: float = 0.012  # route line width / picture height
    max_work_height: int = 200  # ROIs taller than this are downscaled first (fixed compute cost)
    # --- look-ahead and turns ---
    near_m: float = 25.0
    far_m: float = 80.0
    tangent_window_m: float = 10.0  # arc-length half-window for tangent / curvature estimation
    turn_angle_deg: float = 35.0  # route direction deviating from the start direction by more than this -> turn ahead
    turn_search_m: float = 150.0
    curv_preview_m: float = 60.0  # curvature_ahead takes the max curvature within this distance
    curv_window_m: float = 20.0  # arc-length window for curvature estimation (tangent direction change within the window / window length)
    turn_max_radius_m: float = 40.0  # only large-angle turns with radius below this count as a "turn ahead" (gentle curves are left to curvature_ahead)
    turn_persist_m: float = 20.0  # the turn must still hold this far after the hit (rules out local jitter)
    resample_m: float = 2.0
    # --- perspective (while driving, the GTA6 minimap is a forward-tilted 3D view: far parts compressed, parallel lines converge upward) ---
    # persp_horizon_y: normalized y of the vanishing line within the ROI (usually negative = above the ROI); None = flat top-down (GTA V, simulator)
    # How to measure: the route's line width (fixed real width) w(v) ∝ (v − vanishing line); measuring the width at two heights solves it
    # persp_ratio: on the arrow's row, "fore-aft m/px ÷ left-right m/px"; m_per_px is the left-right value on the arrow's row
    persp_horizon_y: float | None = None
    persp_ratio: float = 1.0
    # --- decision thresholds ---
    min_route_len_m: float = 15.0
    max_start_gap_m: float = 25.0  # max distance from the arrow to the route start (the arrow covers the route)
    # Route start farther than connector_min_m from the arrow: find a path along minimap roads that connects to the route (BFS) instead of a straight line
    # (2026-11-27: in the first 1.5 s of following the line off the road, the navigation line nearly always started from another road alongside; a straight fill = through grass and medians)
    connector_min_m: float = 3.0
    # ... but not when the line starts this close to straight ahead and this near: that gap is the faded end of the line itself. In 142
    # recordings 182 of 330 such paths along roads began that way (median gap 3.3 m, just over connector_min_m)
    connector_ahead_deg: float = 30.0
    connector_ahead_m: float = 5.5
    # A route that turns back later is drawn twice, the way back on the other carriageway: follow the line that starts at the car
    prefer_start: bool = True
    # The same with the turn itself on the minimap (one line, bent back): trace it from its start, not from the point nearest to the car
    trace_from_start: bool = True
    back_min_m: float = 12.0  # at least this much route before the point nearest to the car
    back_start_max_m: float = 20.0  # the start is at most this far from the car
    # The line fades out towards the arrow: follow the faint piece back from the first bright pixels (2026-12-20). Share of the line's own
    # colour (without brightness) that still counts; the road itself is at about 0.02, the line 2 m before the arrow at 0.14
    fade_min: float = 0.07
    # Bright line and faint end both farther to the side than this: another lane or road, the faint piece is not used. At 30 the two
    # readings took turns in the middle of a corner (2026-12-20, D77: target 15 deg, then 52 deg to the left, stick to the stop). City
    # drives of that day: 29 such jumps, 19 at 60; first metres of the line off by 2.6 -> 2.3 m where it matters (beside_cmp, flip_live)
    fade_beside_deg: float = 60.0
    fade_max_widths: float = 6.0  # bright line begins farther away than this many line widths: that is no fading (about 3 at 1080p)
    connector_max_m: float = 60.0  # max length of a connection along roads (longer counts as unreachable)
    min_width_ratio: float = 0.35  # measured line width / expected line width
    max_width_ratio: float = 2.6
    open_frac: float = 0.15  # opening kernel / line width
    close_frac: float = 0.5  # closing kernel / line width
    # Components closer to the main component than this many line widths are merged in (icons and overpasses cut the line). 1.5 -> 2.2 (2026-11-21): interstate
    # bridge decks cut the navigation line by 12-14 px; of 825 saved pictures, those with a route read went from 250 to 258, with routes in other pictures nearly unchanged
    merge_gap_frac: float = 2.2
    hide_subtitles: bool = True  # leave out a speaker's name in the route colour lying on the minimap (opgta6/vision/subtitles.py)
    arrow_fill_frac: float = 0.02  # arrow radius / picture height: route pixels within it are filled with their convex hull (plugs the gap under the arrow)
    method: str = "thin"  # thin (thinning, default) | rows (row-by-row scan, heading-up only)
    # --- arrow (required for north-up; for heading-up it can serve as a check that the HUD is present) ---
    arrow_check: bool = False
    arrow_hsv: list[int] = field(default_factory=lambda: [0, 0, 175, 179, 70, 255])  # white arrow
    arrow_radius_frac: float = 0.07  # arrow search radius / ROI height
    arrow_min_frac: float = 0.06  # minimum fraction of arrow-colored pixels within the search circle

    def __post_init__(self) -> None:
        self.roi = tuple(float(v) for v in self.roi)  # type: ignore[assignment]
        self.arrow_xy = tuple(float(v) for v in self.arrow_xy)  # type: ignore[assignment]
        if not self.hsv_ranges:
            self.apply_preset(self.color_preset)
        self.hsv_ranges = [[int(v) for v in r] for r in self.hsv_ranges]

    def apply_preset(self, name: str) -> None:
        if name not in COLOR_PRESETS:
            raise KeyError(f"unknown color preset {name!r}; available: {', '.join(COLOR_PRESETS)}")
        self.color_preset = name
        self.hsv_ranges = [list(r) for r in COLOR_PRESETS[name]]

    # ------------------------------------------------------------ load / save
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MinimapConfig":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            print(f"[minimap] config has unknown fields, ignored: {unknown}", file=sys.stderr)
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def load(cls, path: str | Path | None = None) -> "MinimapConfig":
        """Read .json or .toml (in TOML it may sit inside a [minimap] table)."""
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        if p.suffix.lower() == ".toml":
            with open(p, "rb") as f:
                d = tomllib.load(f)
            d = d.get("minimap", d)
        else:
            d = json.loads(p.read_text())
        return cls.from_dict(d)

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        d = self.to_dict()
        if p.suffix.lower() == ".toml":
            p.write_text("# minimap route settings (generated by tools/minimap_tune.py)\n[minimap]\n" + _toml_body(d))
        else:
            p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
        return p


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"type not supported in TOML: {type(v)}")


def _toml_body(d: dict[str, Any]) -> str:
    # None (e.g. no perspective setting) can't be represented in TOML -> omitted; the default is used when reading back
    return "".join(f"{k} = {_toml_value(v)}\n" for k, v in d.items() if v is not None)


# ====================================================================== result
@dataclass
class MinimapResult:
    found: bool
    reason: str = ""  # reason when not found
    heading_err_rad: float | None = None  # bearing of the near look-ahead point (near_m), left positive
    heading_err_far_rad: float | None = None  # bearing of the far look-ahead point (far_m)
    route_dir_rad: float | None = None  # route tangent direction at the near look-ahead (relative to the car heading)
    curvature: float | None = None  # route curvature at the near look-ahead, 1/m (left positive)
    curvature_ahead: float | None = None  # curvature with the largest magnitude within curv_preview_m (left positive)
    turn_ahead: int = 0  # +1 left turn, -1 right turn, 0 none
    turn_angle_rad: float | None = None
    turn_distance_m: float | None = None
    turn_radius_m: float | None = None
    route_xy: np.ndarray | None = None  # (N, 2) meters, ego coordinates, starting from the route start
    route_len_m: float = 0.0
    start_gap_m: float | None = None
    approach_xy: tuple[float, float] | None = None  # when the route is too far from the arrow (not found), ego coordinates (meters) of the nearest route point
    connector_xy: np.ndarray | None = None  # (N, 2) meters: path from the ego car along minimap roads to the route (starting at [0,0]); None if unreachable
    confidence: float = 0.0
    mask: np.ndarray | None = None  # selected route component (ROI size, uint8 0/255)
    color_mask: np.ndarray | None = None  # all pixels matching the color (after morphology)
    roi_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    arrow_px: tuple[float, float] = (0.0, 0.0)  # arrow pixel position in the original frame
    arrow_dir: tuple[float, float] = (0.0, -1.0)  # unit vector of the arrow (car heading) direction in the image
    route_px: np.ndarray | None = None  # (N, 2) route pixel coordinates in the original frame (for overlays)
    m_per_px: float = 0.0  # meters per pixel in the original frame
    ms: float = 0.0

    @property
    def heading_err_near_rad(self) -> float | None:
        return self.heading_err_rad

    @property
    def path_xy(self) -> np.ndarray | None:
        return self.route_xy

    def point_at(self, s_m: float) -> tuple[float, float] | None:
        if self.route_xy is None or len(self.route_xy) < 2:
            return None
        p = _point_at(self.route_xy, _arclen(self.route_xy), s_m)
        return float(p[0]), float(p[1])

    def plan_fields(self) -> dict[str, Any]:
        """Maps to the fields of opgta6.plan.Plan (turn info goes into debug)."""
        if not self.found:
            return {}
        return {
            "heading_err_rad": self.heading_err_rad,
            "path_xy": self.route_xy,
            "debug": {
                "mm_turn_ahead": self.turn_ahead,
                "mm_turn_distance_m": self.turn_distance_m,
                "mm_curvature_ahead": self.curvature_ahead,
            },
        }


# ====================================================================== geometry helpers
def _arclen(p: np.ndarray) -> np.ndarray:
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    return np.concatenate([[0.0], np.cumsum(d)])


def _point_at(p: np.ndarray, s: np.ndarray, q: float) -> np.ndarray:
    q = min(max(q, 0.0), float(s[-1]))
    return np.array([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])])


def _resample(p: np.ndarray, step: float) -> np.ndarray:
    s = _arclen(p)
    if s[-1] < 1e-6:
        return p[:1].copy()
    n = max(2, int(math.floor(s[-1] / step)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1)


def _smooth(p: np.ndarray, k: int) -> np.ndarray:
    """Moving average (shorter windows at the ends, keeping the start and end positions)."""
    n = len(p)
    if k <= 1 or n < 3:
        return p
    k = min(k, n if n % 2 else n - 1)
    h = k // 2
    c = np.cumsum(np.vstack([np.zeros((1, 2)), p]), axis=0)
    i = np.arange(n)
    a, b = np.maximum(0, i - h), np.minimum(n, i + h + 1)
    return (c[b] - c[a]) / (b - a)[:, None]


def _refine_centerline(path: np.ndarray, mask: np.ndarray, half_w: float) -> np.ndarray:
    """Move skeleton points along the normal to the centroid of the mask cross-section (sub-pixel center line; also removes thinning jaggies)."""
    if len(path) < 3:
        return path
    t = np.gradient(path, axis=0)
    t = _smooth(t, 5)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
    k = max(5, int(2 * half_w) | 1)
    o = np.linspace(-half_w, half_w, k)
    pts = path[:, None, :] + o[None, :, None] * nrm[:, None, :]
    mf = (mask > 0).astype(np.float32)
    v = cv2.remap(mf, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sv = v.sum(axis=1)
    c = (v * o[None, :]).sum(axis=1) / np.maximum(sv, 1e-6)
    ok = sv > 0.25 * k
    c = np.where(ok, np.clip(c, -0.5 * half_w, 0.5 * half_w), 0.0)
    return path + c[:, None] * nrm


_OFFS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _trace_skeleton(sk: np.ndarray, hint: tuple[float, float], fwd: tuple[float, float], min_branch_px: float) -> np.ndarray | None:
    """Starting at the skeleton pixel closest to the arrow (preferring ahead), follow the most "forward" branch to its far end. Returns (M, 2) pixels (u, v)."""
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n < 2:
        return None
    h, w = sk.shape
    idx = np.full((h + 2, w + 2), -1, np.int32)  # a -1 border ring, so no bounds checks are needed
    idx[ys + 1, xs + 1] = np.arange(n, dtype=np.int32)
    nb = np.stack([idx[ys + 1 + dy, xs + 1 + dx] for dy, dx in _OFFS], axis=1)
    du, dv = xs - hint[0], ys - hint[1]
    behind = -(du * fwd[0] + dv * fwd[1])
    score = np.hypot(du, dv) + 2.0 * np.maximum(behind, 0.0)
    s = int(np.argmin(score))
    nbl = nb.tolist()
    depth = [-1] * n
    parent = [-1] * n
    branch = [-1] * n
    depth[s] = 0
    queue = [s]
    head = 0
    while head < len(queue):
        i = queue[head]
        head += 1
        di, bi = depth[i] + 1, branch[i]
        for j in nbl[i]:
            if j >= 0 and depth[j] < 0:
                depth[j] = di
                parent[j] = i
                branch[j] = j if i == s else bi
                queue.append(j)
    # Farthest point and starting direction of each branch
    best = None
    best_score = -1e9
    far: dict[int, int] = {}
    for i in queue[1:]:
        b = branch[i]
        if b not in far or depth[i] > depth[far[b]]:
            far[b] = i
    if not far:
        return np.array([[xs[s], ys[s]]], np.float64)
    for f in far.values():
        # Starting direction: about 6 pixels along the branch
        k = f
        while depth[k] > 6:
            k = parent[k]
        vx, vy = xs[k] - xs[s], ys[k] - ys[s]
        nrm = math.hypot(vx, vy) or 1.0
        cosang = (vx * fwd[0] + vy * fwd[1]) / nrm
        sc = cosang + (0.0 if depth[f] >= min_branch_px else -3.0) + 1e-3 * depth[f]
        if sc > best_score:
            best_score, best = sc, f
    path = []
    k = best
    while k >= 0:
        path.append(k)
        k = parent[k]
    path.reverse()
    return np.stack([xs[path], ys[path]], axis=1).astype(np.float64)


def road_masks(hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Road and ground (grass) masks (bool) for the GTA6 minimap; both daytime and dusk/night palettes were measured (2026-11-27).
    Road: gray (low saturation) or daytime beige (H ≤ 33) + the navigation cyan drawn on roads; grass: daytime green / dry yellow-green grass (H 34-77), dark teal at night (H 78-100, dark).
    Pale green grass (S 30-60) also matches "gray" -> subtracted from road."""
    h, s, v = (hsv[..., i].astype(np.int32) for i in range(3))
    cyan = (h >= 70) & (h <= 96) & (s >= 35) & (v >= 185)
    # Night grass V 35-48; faded navigation-line tail V 64-86 -> threshold 60
    # Daytime dry grass is yellow-green (H 36-40, S 52-83), beige roads H 16-31, S ≤ 49 -> grass starts at H 34
    # Daytime light fields H 44-72, S 18-50, V 133-170 (very low saturation, but green hue; daytime road hues are all ≤ 31)
    green = (((h > 33) & (h < 78) & ((s >= 30) | ((s >= 15) & (v > 100))))
             | ((h >= 78) & (h <= 100) & (s >= 100) & (v <= 60))) & ~cyan
    # Night roads are bluish gray (H 110-126, S 37-51, V 79-88) -> low-saturation threshold 60; night water has S ≥ 70 and doesn't get mixed in
    road = (((s < 60) & (v > 55)) | ((h <= 33) & (s < 60) & (v > 90)) | cyan) & ~green
    return road, green


def water_mask(hsv: np.ndarray) -> np.ndarray:
    """Water on the GTA6 minimap (bool). Measured 2026-12-19 over 308 recordings: by day teal H 91-97, S 74-131, V 105-172; at
    night purple H 117-122, S 83-110, V 60-82. City blocks and buildings at night are H 111-116, the GPS line is brighter (V >= 185)
    and the blue flashing while wanted is H 102-112."""
    h, s, v = (hsv[..., i].astype(np.int32) for i in range(3))
    return (((h >= 90) & (h <= 98) & (s >= 70) & (s <= 140) & (v >= 100) & (v <= 178))
            | ((h >= 117) & (h <= 124) & (s >= 78) & (s <= 130) & (v >= 55) & (v <= 112)))


def road_path(road: np.ndarray, seeds: np.ndarray, targets: np.ndarray, max_steps: int) -> np.ndarray | None:
    """Walk the road mask from seeds to the nearest targets (8-connected BFS); returns the pixel path (N, 2) (x, y), None if unreachable."""
    from collections import deque

    h, w = road.shape
    passable = road | targets | seeds
    parent = np.full(h * w, -1, np.int64)
    dist = np.full(h * w, -1, np.int32)
    q: deque[int] = deque()
    for y, x in zip(*np.nonzero(seeds)):
        i = int(y) * w + int(x)
        dist[i] = 0
        q.append(i)
    tflat = targets.ravel()
    pflat = passable.ravel()
    nb = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    hit = -1
    while q:
        i = q.popleft()
        if tflat[i] and dist[i] > 0:
            hit = i
            break
        if dist[i] >= max_steps:
            continue
        y, x = divmod(i, w)
        for dy, dx in nb:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w:
                j = yy * w + xx
                if dist[j] < 0 and pflat[j]:
                    dist[j] = dist[i] + 1
                    parent[j] = i
                    q.append(j)
    if hit < 0:
        return None
    path = []
    i = hit
    while i >= 0:
        y, x = divmod(i, w)
        path.append((x, y))
        i = int(parent[i])
    return np.array(path[::-1], np.float64)


def _line_start(sk: np.ndarray, border_dt: np.ndarray, inside_px: float) -> np.ndarray | None:
    """Skeleton path from the end inside the minimap to the one place where the line leaves it, (M, 2) pixels (u, v). None = the
    line does not have exactly one end inside and one at the border."""
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n < 2:
        return None
    h, w = sk.shape
    idx = np.full((h + 2, w + 2), -1, np.int32)
    idx[ys + 1, xs + 1] = np.arange(n, dtype=np.int32)
    nb = np.stack([idx[ys + 1 + dy, xs + 1 + dx] for dy, dx in _OFFS], axis=1)
    bd = border_dt[ys, xs]
    out = np.nonzero(bd < 0.5 * inside_px)[0]
    if not len(out) or np.hypot(xs[out] - xs[out[0]], ys[out] - ys[out[0]]).max() > 1.5 * inside_px:
        return None  # ends inside (destination on the map), or leaves the minimap at several places
    s = int(out[np.argmin(bd[out])])
    nbl = nb.tolist()
    parent = [-2] * n
    parent[s] = -1
    queue = [s]
    for i in queue:  # breadth first: the last one is the farthest
        for j in nbl[i]:
            if j >= 0 and parent[j] == -2:
                parent[j] = i
                queue.append(j)
    k = queue[-1]
    if bd[k] < inside_px:
        return None
    path = []
    while k >= 0:
        path.append(k)
        k = parent[k]
    return np.stack([xs[path], ys[path]], axis=1).astype(np.float64)


def _trace_rows(mask: np.ndarray, hint: tuple[float, float], max_jump: float) -> np.ndarray | None:
    """Row-by-row scan (heading-up): from the arrow's row upward, take the midpoint of the run closest to the previous center in each row."""
    u_prev = hint[0]
    pts = []
    v0 = int(round(hint[1]))
    for v in range(min(v0, mask.shape[0] - 1), -1, -1):
        cols = np.flatnonzero(mask[v])
        if len(cols) == 0:
            if pts:
                break
            continue
        splits = np.flatnonzero(np.diff(cols) > 1) + 1
        runs = np.split(cols, splits)
        centers = np.array([(r[0] + r[-1]) / 2.0 for r in runs])
        j = int(np.argmin(np.abs(centers - u_prev)))
        if abs(centers[j] - u_prev) > max_jump and pts:
            break
        u_prev = centers[j]
        pts.append((u_prev, float(v)))
    return np.array(pts, np.float64) if len(pts) >= 2 else None


# ====================================================================== main class
class MinimapRoute:
    """Read the GPS route from the minimap. process(bgr) -> MinimapResult; draw(img, result) overlays it."""

    def __init__(self, cfg: MinimapConfig | None = None) -> None:
        self.cfg = cfg or MinimapConfig()
        self._geom_key: tuple | None = None
        self._prev_heading: float | None = None
        self.has_thinning = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning")

    def set_config(self, cfg: MinimapConfig) -> None:
        self.cfg = cfg
        self._geom_key = None

    # ------------------------------------------------------------ geometry cache
    def _geometry(self, w: int, h: int) -> None:
        c = self.cfg
        key = (
            w, h, c.roi, c.arrow_xy, c.corner_radius_frac, c.max_work_height, c.route_width_frac,
            c.open_frac, c.close_frac, c.merge_gap_frac, c.arrow_fill_frac, c.arrow_radius_frac,
        )
        if key == self._geom_key:
            return
        x0 = int(round(min(c.roi[0], c.roi[2]) * w))
        x1 = int(round(max(c.roi[0], c.roi[2]) * w))
        y0 = int(round(min(c.roi[1], c.roi[3]) * h))
        y1 = int(round(max(c.roi[1], c.roi[3]) * h))
        x0, y0 = max(0, min(w - 2, x0)), max(0, min(h - 2, y0))
        x1, y1 = max(x0 + 2, min(w, x1)), max(y0 + 2, min(h, y1))
        self.roi_px = (x0, y0, x1, y1)
        rw, rh = x1 - x0, y1 - y0
        self.scale = min(1.0, c.max_work_height / rh)  # working resolution / original
        self.work_wh = (max(2, int(round(rw * self.scale))), max(2, int(round(rh * self.scale))))
        ww, wh = self.work_wh
        self.arrow_w = (c.arrow_xy[0] * ww, c.arrow_xy[1] * wh)  # arrow position in working coordinates
        # meters per pixel in the original frame -> meters per pixel in working coordinates
        self.mpp_frame = c.m_per_px * c.ref_height / h
        self.mpp = self.mpp_frame / self.scale
        self.width_px = max(1.0, c.route_width_frac * h * self.scale)  # expected line width in working coordinates
        # Kernels must be odd: OpenCV's even kernels have an off-center anchor, so open/close would shift the mask by one pixel
        k_open = int(round(c.open_frac * self.width_px)) | 1
        k_close = int(round(c.close_frac * self.width_px)) | 1
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)) if k_open >= 3 else None
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)) if k_close >= 3 else None
        g = max(3, int(round(c.merge_gap_frac * self.width_px)) | 1)
        self.k_merge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g))
        self.arrow_fill_px = int(round(c.arrow_fill_frac * h * self.scale))
        # Rounded-corner mask
        cm = np.full((wh, ww), 255, np.uint8)
        r = int(round(c.corner_radius_frac * min(ww, wh)))
        if r >= 2:
            cm[:] = 0
            cv2.rectangle(cm, (r, 0), (ww - 1 - r, wh - 1), 255, -1)
            cv2.rectangle(cm, (0, r), (ww - 1, wh - 1 - r), 255, -1)
            for cx, cy in ((r, r), (ww - 1 - r, r), (r, wh - 1 - r), (ww - 1 - r, wh - 1 - r)):
                cv2.circle(cm, (cx, cy), r, 255, -1)
        self.corner_mask = cm
        # Distance to the minimap border (including corners): where the route is cut by the border, thinning branches must be trimmed
        padded = cv2.copyMakeBorder(cm, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        self.border_dt = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        ar = max(2, int(round(c.arrow_radius_frac * wh)))
        am = np.zeros((wh, ww), np.uint8)
        cv2.circle(am, (int(round(self.arrow_w[0])), int(round(self.arrow_w[1]))), ar, 255, -1)
        self.arrow_disc = am
        self.arrow_disc_n = max(1, int(np.count_nonzero(am)))
        self._geom_key = key

    @staticmethod
    def _fill_holes(mask: np.ndarray, max_area: float) -> np.ndarray:
        """Fill background holes fully enclosed by foreground with area below max_area."""
        inv = (mask == 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        if n <= 2:
            return mask
        h, w = mask.shape
        out = mask
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area > max_area or x == 0 or y == 0 or x + bw >= w or y + bh >= h:
                continue
            if out is mask:
                out = mask.copy()
            out[lab == i] = 255
        return out

    # ------------------------------------------------------------ color
    @staticmethod
    def hsv_mask(hsv: np.ndarray, ranges: list[list[int]]) -> np.ndarray:
        """Union of several HSV ranges (wraps around 0 when h_lo > h_hi)."""
        out = None
        for r in ranges:
            hl, sl, vl, hh, sh, vh = (int(v) for v in r)
            if hl <= hh:
                m = cv2.inRange(hsv, (hl, sl, vl), (hh, sh, vh))
            else:
                m = cv2.inRange(hsv, (hl, sl, vl), (179, sh, vh)) | cv2.inRange(hsv, (0, sl, vl), (hh, sh, vh))
            out = m if out is None else (out | m)
        return out if out is not None else np.zeros(hsv.shape[:2], np.uint8)

    def _arrow_dir(self, hsv: np.ndarray) -> tuple[tuple[float, float] | None, float]:
        """Arrow direction (unit vector in the image) and the arrow-color fraction within the search circle. The triangle's "sharpest vertex" sets the direction."""
        m = self.hsv_mask(hsv, [self.cfg.arrow_hsv]) & self.arrow_disc
        frac = float(np.count_nonzero(m)) / self.arrow_disc_n
        if frac < self.cfg.arrow_min_frac:
            return None, frac
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None, frac
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 4:
            return None, frac
        mo = cv2.moments(cnt)
        cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
        tri = cv2.minEnclosingTriangle(cnt.astype(np.float32))[1]
        if tri is None:
            return None, frac
        tri = tri.reshape(-1, 2)
        # Sharpest vertex = the one farthest from the midpoint of the other two
        best, best_d = None, -1.0
        for i in range(3):
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            d = float(np.linalg.norm(a - (b + c) / 2))
            if d > best_d:
                best, best_d = a, d
        vx, vy = best[0] - cx, best[1] - cy
        n = math.hypot(vx, vy)
        if n < 1e-6:
            return None, frac
        return (vx / n, vy / n), frac

    # ------------------------------------------------------------ main flow
    def px_to_ego(self, path_px: np.ndarray, fwd: tuple[float, float] = (0.0, -1.0)) -> np.ndarray:
        """Working-coordinate pixels -> ego coordinates (x forward, y left, meters). With a perspective setting (heading-up), convert via the ground homography:
        left-right m/px is inversely proportional to the "distance to the vanishing line"; fore-aft distance = r·mpp·da·(da/d − 1) (da, d = distance from the arrow row and from that row to the vanishing line)."""
        c = self.cfg
        du = path_px[:, 0] - self.arrow_w[0]
        dv = path_px[:, 1] - self.arrow_w[1]
        if c.persp_horizon_y is not None and c.heading_up:
            vh = c.persp_horizon_y * self.work_wh[1]
            da = self.arrow_w[1] - vh
            if da > 1.0:
                d = np.maximum(path_px[:, 1] - vh, 0.08 * da)  # clamp when too close to the vanishing line (error explodes far away)
                k = da / d
                return np.stack([c.persp_ratio * self.mpp * da * (k - 1.0), -du * self.mpp * k], axis=1)
        fx, fy = fwd
        return np.stack([(du * fx + dv * fy) * self.mpp, (du * fy - dv * fx) * self.mpp], axis=1)

    def ego_to_px(self, xy: np.ndarray) -> np.ndarray:
        """Inverse of px_to_ego (heading-up minimap): ego coordinates (x forward, y left, meters) -> working-coordinate pixels."""
        c = self.cfg
        p = np.asarray(xy, float).reshape(-1, 2)
        x, y = p[:, 0], p[:, 1]
        if c.persp_horizon_y is not None and c.heading_up:
            vh = c.persp_horizon_y * self.work_wh[1]
            da = self.arrow_w[1] - vh
            if da > 1.0:
                k = np.maximum(1.0 + x / (c.persp_ratio * self.mpp * da), 1e-3)
                return np.stack([self.arrow_w[0] - y / (self.mpp * k), vh + da / k], axis=1)
        return np.stack([self.arrow_w[0] - y / self.mpp, self.arrow_w[1] - x / self.mpp], axis=1)

    def path_terrain(self, xy: np.ndarray, hsv: np.ndarray | None = None, x_min: float = 5.0, x_max: float = 22.0,
                     step_m: float = 1.0, run_m: float = 4.0, half_w: float = 1.5) -> tuple[float | None, float, float] | None:
        """Check the path openpilot wants to drive (camera coordinates: x forward, y left, meters) against minimap roads: how far ahead does the path start running over grass?

        -> (off_m, checked_m, road_frac): off_m = start of the first continuous stretch of grass ≥ run_m meters (None if there is none); checked_m = how far
        was checked (stops at the minimap border); road_frac = fraction of checked points on road. No usable minimap (process not run yet) -> None.
        It counts only if the whole car would be on grass: the path point and points half_w meters to each side, 3x3 pixels each, grass ≥ 60% and road < 20%.
        Looking at the center line alone gave constant false alarms on highways driven next to the median (minimap road width is inaccurate; the median's green strip is right beside the lane).
        2026-11-27: without lane markings openpilot followed the model path across a junction onto the embankment under an overpass (run 60) and into residential grass
        (run 54); the out-of-bounds check next to the arrow only fires after the car has already been on grass for 1 s.
        """
        hsv = hsv if hsv is not None else getattr(self, "last_hsv", None)
        if hsv is None or self._geom_key is None:
            return None
        p = np.asarray(xy, float).reshape(-1, 2)
        if len(p) < 2:
            return None
        s = _arclen(p)
        qs = np.arange(0.0, s[-1], step_m)
        pts = np.stack([np.interp(qs, s, p[:, 0]), np.interp(qs, s, p[:, 1])], axis=1)
        if len(pts) < 3:
            return None  # path too short (stopped)
        tan = np.gradient(pts, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
        nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)  # left-hand side of the path
        keep = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max)
        pts, nrm = pts[keep], nrm[keep]
        if len(pts) < 2:
            return None
        road, green = road_masks(hsv)
        h, w = road.shape
        pxs = [self.ego_to_px(pts + k * half_w * nrm) for k in (0.0, 1.0, -1.0)]

        def cell(u: float, v: float) -> tuple[float, float] | None:
            iu, iv = int(round(u)), int(round(v))
            if not (1 <= iu < w - 1 and 1 <= iv < h - 1) or self.corner_mask[iv, iu] == 0 or self.border_dt[iv, iu] < 2.0:
                return None  # left the minimap
            return road[iv - 1:iv + 2, iu - 1:iu + 2].mean(), green[iv - 1:iv + 2, iu - 1:iu + 2].mean()

        n_road = n = 0
        run_start = None
        checked = float(pts[0, 0])
        for i, (xm, _) in enumerate(pts):
            cells = [cell(*pp[i]) for pp in pxs]
            if cells[0] is None:
                break
            n += 1
            checked = float(xm)
            n_road += cells[0][0] >= 0.2
            if all(c is not None and c[1] >= 0.6 and c[0] < 0.2 for c in cells):
                run_start = xm if run_start is None else run_start
                if xm - run_start >= run_m - 1e-6:
                    return float(run_start), checked, n_road / max(n, 1)
            else:
                run_start = None
        return None, checked, n_road / max(n, 1)

    def _bearing(self, px, fwd) -> float:
        """Degrees between straight ahead and a working pixel, seen from the arrow."""
        dx, dy = float(px[0]) - self.arrow_w[0], float(px[1]) - self.arrow_w[1]
        return abs(math.degrees(math.atan2(dx * fwd[1] - dy * fwd[0], dx * fwd[0] + dy * fwd[1])))

    def _faint_piece(self, roi: np.ndarray, mask: np.ndarray, fwd) -> np.ndarray | None:
        """The piece of the line between the arrow and its first bright pixels, as extra mask pixels. The game fades the line out towards
        the arrow, so the colour ranges miss it. Looked for only ahead of the arrow and no farther than the bright line begins: strips no
        wider than the line whose tint is the line's, mixed into the surroundings, and which join the bright line. Brightness is
        ignored: kerbs and blocks differ in it too."""
        c, w = self.cfg, self.width_px
        ys, xs = np.nonzero(mask)
        if c.fade_min <= 0.0 or len(xs) < 4:
            return None
        ax, ay = self.arrow_w
        dist = np.hypot(xs - ax, ys - ay)
        gap = float(dist.min())
        if not 1.2 * w < gap < c.fade_max_widths * w:
            return None
        n = int(np.argmin(dist))
        beside = self._bearing((xs[n], ys[n]), fwd) > c.fade_beside_deg
        near = dist < gap + 4.0 * w
        line = np.median(roi[ys[near], xs[near]].astype(np.float32), axis=0)
        line = line - line.mean()
        n2 = float(line @ line)
        if n2 < 900.0:
            return None  # a grey line: nothing to tell it by
        r = gap + 1.5 * w
        pad = int(2.5 * w) + 2
        u0, u1 = max(0, int(ax - r) - pad), min(mask.shape[1], int(ax + r) + pad)
        v0, v1 = max(0, int(ay - r) - pad), min(mask.shape[0], int(ay + r) + pad)
        img = roi[v0:v1, u0:u1].astype(np.float32)
        tint = (img @ (line / n2)).astype(np.float32)  # line sums to 0: grey and brightness cancel out
        k = int(round(2.4 * w)) | 1
        strip = cv2.morphologyEx(tint, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))  # whatever is wider than 2.4 line widths is background
        g = max(3, int(round(w)) | 1)
        on = strip > np.maximum(c.fade_min, 0.35 * cv2.dilate(strip, np.ones((g, g), np.uint8)))
        gy, gx = np.mgrid[v0:v1, u0:u1].astype(np.float32)
        gx -= ax
        gy -= ay
        on &= (np.hypot(gx, gy) < r) & (gx * fwd[0] + gy * fwd[1] > 0.6 * w)
        old = mask[v0:v1, u0:u1] > 0
        new = cv2.morphologyEx((on & ~old).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, lab = cv2.connectedComponents((new > 0).astype(np.uint8) | old.astype(np.uint8), connectivity=8)
        keep = np.unique(lab[old])
        new = (new > 0) & np.isin(lab, keep[keep > 0])
        if int(new.sum()) < 0.5 * w * w:
            return None
        if beside:
            # The bright part begins well to the side. At a corner the faint end still lies ahead of us; a line in another lane or on
            # another road is beside us there too, and joining its end would mean driving there sideways
            d = np.where(new, np.hypot(gx, gy), np.inf)
            end = d < max(float(d.min()), 1.2 * w) + 0.6 * w
            if self._bearing((float(gx[end].mean()) + ax, float(gy[end].mean()) + ay), fwd) > c.fade_beside_deg:
                return None
        out = np.zeros_like(mask)
        out[v0:v1, u0:u1][new] = 255
        return out & self.corner_mask

    def _connector(self, hsv: np.ndarray, route_mask: np.ndarray, fwd) -> np.ndarray | None:
        """Path from the arrow along minimap roads to the route (route_mask), in ego meters (N, 2), starting at [0, 0]; None if unreachable.
        Done at half resolution (BFS over about 10-20 thousand cells)."""
        c = self.cfg
        road, _ = road_masks(hsv)
        f = 2
        hh, ww = road.shape[0] // f, road.shape[1] // f
        if hh < 4 or ww < 4:
            return None
        def down(m: np.ndarray, frac: float) -> np.ndarray:
            a = cv2.resize(m[: hh * f, : ww * f].astype(np.float32), (ww, hh), interpolation=cv2.INTER_AREA)
            return a > frac
        # A cell counts as road only if more than half is road (no closing): grass medians are often just 2-3 px wide; filling holes or "any bit counts" would erase them and the connection would cut straight through
        r = down(road, 0.5) & down(self.corner_mask > 0, 0.5)
        tg = down(route_mask > 0, 0.25)
        ax, ay = self.arrow_w[0] / f, self.arrow_w[1] / f
        yy, xx = np.mgrid[0:hh, 0:ww]
        dd = np.hypot(xx - ax, yy - ay)
        rad = max(2.0, 0.5 * np.sqrt(self.arrow_disc_n / np.pi) + 1.5)  # outer edge of the arrow disc (covering the road beneath)
        seeds = (dd <= rad + 1.5) & (r | (dd <= rad))
        if tg[seeds].any():
            return None  # route right next to the arrow: no connection needed
        max_steps = int(c.connector_max_m / (self.mpp * f)) + 1
        path = road_path(r, seeds, tg, max_steps)
        if path is None or len(path) < 2:
            return None
        px = path * f + 0.5 * (f - 1)
        px = _smooth(px, 3) if len(px) >= 5 else px
        x0, y0 = self.roi_px[0], self.roi_px[1]
        self.last_connector_px = np.stack([x0 + px[:, 0] / self.scale, y0 + px[:, 1] / self.scale], axis=1)  # for overlay / debugging
        xy = self.px_to_ego(px, fwd)
        return np.vstack([[0.0, 0.0], xy])

    def strip_between(self, route_xy: np.ndarray, heading_deg: float = 0.0, xs: tuple = (3.0, 4.5, 6.0, 8.0)) -> float | None:
        """Widest strip (m) that is not road between the car and the GPS line, on sideways cuts xs metres ahead: a median or verge.

        route_xy: the line in the car frame; heading_deg: the arrow angle (process() works in the camera frame). Grass comes
        from road_masks; medians in towns are plain gray like the road, only darker (measured by day: road V 118-138, median
        101-116; at night navy, also darker), so they are judged against the road right in front of the arrow. None = no picture or line too short."""
        hsv = getattr(self, "last_hsv", None)
        if hsv is None or self._geom_key is None:
            return None
        p = np.asarray(route_xy, float)
        if len(p) < 3 or p[-1, 0] < max(xs):
            return None
        _, green = road_masks(hsv)
        h, w = green.shape
        a = np.radians(-heading_deg)
        rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

        def px(q: np.ndarray) -> np.ndarray:
            u = np.round(self.ego_to_px(q @ rot)).astype(int)
            return np.stack([np.clip(u[:, 0], 0, w - 1), np.clip(u[:, 1], 0, h - 1)], axis=1)

        near = px(np.stack([np.repeat(np.linspace(2.5, 5.0, 8), 3), np.tile([-0.6, 0.0, 0.6], 8)], axis=1))
        ref = float(np.median(hsv[near[:, 1], near[:, 0], 2]))
        widest, step = 0.0, 0.2
        for x in xs:
            y1 = float(np.interp(x, p[:, 0], p[:, 1]))
            ys = np.arange(0.0, max(0.0, abs(y1) - 0.8), step) * np.sign(y1)  # the line itself and its dark edge don't count
            if len(ys) < 3:
                continue
            q = px(np.stack([np.full_like(ys, x), ys], axis=1))
            c = hsv[q[:, 1], q[:, 0]]
            line = (c[:, 0] >= 70) & (c[:, 0] <= 100) & (c[:, 1] >= 60)  # the faded tail of the GPS line is dark teal
            off = green[q[:, 1], q[:, 0]] | (~line & (c[:, 2] < 0.93 * ref))
            run = 0
            for o in off:
                run = run + 1 if o else 0
                widest = max(widest, run * step)
        return widest

    def over_water(self, path: np.ndarray, run_m: float = 3.0, max_m: float = 40.0) -> bool:
        """Does this path (camera frame: x forward, y left, metres) run through at least run_m metres of water? Bridges are drawn as
        road and don't count. 2026-12-19, opbridge_20261219_132146: with no GPS line in view the car drove straight towards the
        destination pin, which was across the river."""
        hsv = getattr(self, "last_hsv", None)
        p = np.asarray(path, float).reshape(-1, 2)
        if hsv is None or self._geom_key is None or len(p) < 2:
            return False
        s, step = _arclen(p), 0.5
        q = np.arange(0.0, min(float(s[-1]), max_m), step)
        px = np.round(self.ego_to_px(np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1))).astype(int)
        water = water_mask(hsv)
        h, w = water.shape
        run = 0
        for u, v in px:
            if not (1 <= u < w - 1 and 1 <= v < h - 1):
                break
            run = run + 1 if water[v - 1:v + 2, u - 1:u + 2].mean() >= 0.6 else 0
            if run * step >= run_m:
                return True
        return False

    def _terrain_check(self, hsv: np.ndarray, target_px: tuple[float, float]) -> tuple[bool, bool]:
        """(Arrow on road?, is more than 30% of the straight line from the arrow to target grass?). The arrow has a black outline ring; the sampling ring sits outside it;
        hugging the roadside, half on grass (road ≥ 0.2), still counts as on road."""
        road, green = road_masks(hsv)
        ax, ay = self.arrow_w
        h, w = road.shape
        rad = 0.5 * np.sqrt(self.arrow_disc_n / np.pi)
        yy, xx = np.mgrid[0:h, 0:w]
        dd = np.hypot(xx - ax, yy - ay)
        ring = (dd >= rad + 2.5) & (dd <= rad + 6.0)
        on_road = bool(ring.sum() > 0 and road[ring].mean() >= 0.2)
        tx, ty = target_px
        n = max(2, int(np.hypot(tx - ax, ty - ay)))
        ts = np.linspace(0.0, 1.0, n)
        px = np.clip(np.round(ax + (tx - ax) * ts).astype(int), 0, w - 1)
        py = np.clip(np.round(ay + (ty - ay) * ts).astype(int), 0, h - 1)
        keep = np.hypot(px - ax, py - ay) > rad + 2.5  # exclude the arrow disc and black outline
        g = green[py[keep], px[keep]] if keep.sum() >= 2 else np.zeros(0, bool)
        run = best = 0
        for v in g:  # longest continuous grass run: a thin median is a small part of the whole line, but it is one continuous stretch
            run = run + 1 if v else 0
            best = max(best, run)
        crosses = bool(len(g) and (g.mean() >= 0.3 or best >= 3))
        return on_road, crosses

    def process(self, bgr: np.ndarray) -> MinimapResult:
        before = self._prev_heading
        res, faint = self._process(bgr, True)
        if not res.found and faint:  # e.g. a bridge cuts the line and only the near end was taken: as without the faint piece
            self._prev_heading = before
            res, _ = self._process(bgr, False)
        return res

    def _process(self, bgr: np.ndarray, with_faint: bool) -> tuple[MinimapResult, bool]:
        t0 = time.perf_counter()
        faint = None
        c = self.cfg
        h, w = bgr.shape[:2]
        self._geometry(w, h)
        x0, y0, x1, y1 = self.roi_px
        res = MinimapResult(found=False, roi_px=self.roi_px, m_per_px=self.mpp_frame)
        res.arrow_px = (x0 + self.arrow_w[0] / self.scale, y0 + self.arrow_w[1] / self.scale)
        roi = bgr[y0:y1, x0:x1]
        if self.scale < 1.0:
            # Downscale factor is mild (about 0.77 at 1080p): linear interpolation is much faster than INTER_AREA and thick lines are unaffected
            roi = cv2.resize(roi, self.work_wh, interpolation=cv2.INTER_LINEAR if self.scale > 0.5 else cv2.INTER_AREA)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        self.last_hsv = hsv  # path_terrain() reuses it (no second color-space conversion)

        def done(reason: str) -> MinimapResult:
            res.reason = reason
            res.ms = (time.perf_counter() - t0) * 1e3
            self._prev_heading = None
            return res

        fwd: tuple[float, float] = (0.0, -1.0)
        if not c.heading_up or c.arrow_check:
            d, frac = self._arrow_dir(hsv)
            if d is None:
                return done(f"arrow_not_found({frac:.2f})"), faint is not None
            if not c.heading_up:
                fwd = d
        res.arrow_dir = fwd

        mask = self.hsv_mask(hsv, c.hsv_ranges)
        mask &= self.corner_mask
        if c.hide_subtitles:
            # the speaker's name has the colour of the GPS line
            sx, sy = mask.shape[1] / (x1 - x0), mask.shape[0] / (y1 - y0)
            for box in subtitle_boxes(bgr, x1 / w):
                if (name := route_coloured(bgr, box)) is not None:
                    u0, v0, u1, v1 = name
                    mask[max(0, int((v0 - y0) * sy)) : max(0, math.ceil((v1 - y0) * sy)), max(0, int((u0 - x0) * sx)) : max(0, math.ceil((u1 - x0) * sx))] = 0
        if self.k_open is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        if self.k_close is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        faint = self._faint_piece(roi, mask, fwd) if with_faint else None
        if faint is not None:
            mask = mask | faint
        res.color_mask = mask
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = 0.5 * self.width_px * self.width_px
        cand = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        if not cand:
            return done("no_route_pixels"), faint is not None
        # Each component's closest distance to the arrow
        ys, xs = np.nonzero(labels)
        lab = labels[ys, xs]
        dist = np.hypot(xs - self.arrow_w[0], ys - self.arrow_w[1])
        dmin = np.full(n_lab, np.inf)
        np.minimum.at(dmin, lab, dist)
        best = min(cand, key=lambda i: dmin[i])
        start_gap_m = float(dmin[best]) * self.mpp
        res.start_gap_m = start_gap_m
        if start_gap_m > c.max_start_gap_m:
            # Nearest route point (e.g. parked in a lot with the route on the street beside it) -> report its direction so the upper layer drives toward it
            k = int(np.argmin(np.where(lab == best, dist, np.inf)))
            q = self.px_to_ego(np.array([[float(xs[k]), float(ys[k])]]), fwd)[0]
            res.approach_xy = (float(q[0]), float(q[1]))
            on_road, crosses = self._terrain_check(hsv, (float(xs[k]), float(ys[k])))
            if crosses:
                # A straight line there would cross grass: follow roads if a connection exists; if on road and no connection -> don't drive straight there (keep driving on our own road; GTA will reroute)
                res.connector_xy = self._connector(hsv, labels == best, fwd)
                if res.connector_xy is None and on_road:
                    res.approach_xy = None
            return done(f"route_far_from_arrow({start_gap_m:.0f}m)"), faint is not None
        # Try up to 3 components from near to far: the one closest to the arrow may be just a small piece cut off by an overpass (not line-like),
        # with the real route a few meters away (2026-11-21 run 48: interstate bridge decks over two lanes cut the line twice)
        fail = None
        got = None
        order = sorted(cand, key=lambda i: dmin[i])
        if c.prefer_start:
            order, cand = self._start_first(labels, order, dmin, stats)
        for best in order[:3]:
            if float(dmin[best]) * self.mpp > c.max_start_gap_m:
                break
            got = self._trace_component(labels, best, cand, fwd)
            if isinstance(got, str):
                fail = fail or got
                got = None
                continue
            res.start_gap_m = float(dmin[best]) * self.mpp
            break
        if got is None:
            return done(fail or "trace_failed"), faint is not None
        route_mask, trace_mask, area, path_px, width_ratio = got
        res.mask = route_mask
        # Thinning splits the ends of a thick line (line tips, ROI-edge cuts) into short branches -> trim about half a line width at both ends;
        # when the end touches the minimap border (route leaves the frame), trim back further to at least 0.9 line widths from the border
        trim = int(round(0.5 * self.width_px))
        if len(path_px) > 4 * trim + 2:
            path_px = path_px[trim : len(path_px) - trim]
        bd = self.border_dt[
            np.clip(np.round(path_px[:, 1]).astype(int), 0, self.work_wh[1] - 1),
            np.clip(np.round(path_px[:, 0]).astype(int), 0, self.work_wh[0] - 1),
        ]
        k = len(path_px)
        while k > 2 and bd[k - 1] < 0.9 * self.width_px:
            k -= 1
        path_px = path_px[:k]
        # Sub-pixel center line: centroid of the mask cross-section along the normal
        path_px = _refine_centerline(path_px, trace_mask, 0.8 * self.width_px)
        path_px = _smooth(path_px, 5)

        if faint is not None:
            # The car is a little beside the line: the way to it must not become steeper than this. But never skip the corner: with the
            # line 5 m to our right, the street after a right turn is to the side as well; all of it was skipped and the rest was a straight
            # line across the corner (2026-12-20, D76: turned in 8 m too early, then swung back)
            b = [self._bearing(q, fwd) for q in path_px[: max(1, len(path_px) - 4)]]
            n = next((i for i, x in enumerate(b) if x <= c.connector_ahead_deg), int(np.argmin(b)))
            if n:
                path_px = path_px[n:]
                res.start_gap_m = float(np.hypot(*(path_px[0] - self.arrow_w))) * self.mpp

        # Pixels -> ego coordinates (meters): forward = arrow direction, left = arrow direction rotated 90° counterclockwise (as seen on screen)
        xy = self.px_to_ego(path_px, fwd)
        conn = None
        on_road = crosses = False
        # If the arrow lies on the route's backward extension (angle < 30°) -> the gap is the navigation line's tail fading near the arrow (faded cyan blended with the road beneath,
        # yellow-green by day, dark teal at night, looks like grass): fill with a straight line as before. Only check when the arrow is "beside" the route (another parallel road)
        m = min(len(path_px) - 1, max(1, int(round(2.0 / self.mpp))))
        d0 = path_px[m] - path_px[0]
        back = np.array(self.arrow_w) - path_px[0]
        nd, nb = float(np.hypot(*d0)), float(np.hypot(*back))
        aligned = nd > 0 and nb > 0 and float(np.dot(-d0, back)) / (nd * nb) > math.cos(math.radians(30.0))
        # Right before a corner the line bends at once, so its direction says nothing: look where it starts
        if res.start_gap_m is not None and res.start_gap_m <= c.connector_ahead_m and nb > 0:
            aligned = aligned or float(np.dot(-back, fwd)) / nb > math.cos(math.radians(c.connector_ahead_deg))
        if res.start_gap_m is not None and res.start_gap_m > c.connector_min_m and not aligned:
            # Change only when "a straight fill would cross grass": the normal case (route drawn in the road center, ego car in the next lane) still gets a straight fill, behavior unchanged
            on_road, crosses = self._terrain_check(hsv, (float(path_px[0, 0]), float(path_px[0, 1])))
            if crosses:
                conn = self._connector(hsv, route_mask, fwd)
        if conn is not None:
            # Connect along roads to the route: drop the route part before the junction point (behind it), so the path doesn't fold back
            jx, jy = conn[-1]
            k0 = int(np.argmin(np.hypot(xy[:, 0] - jx, xy[:, 1] - jy)))
            xy = np.vstack([conn, xy[k0 + 1 :]])
            res.connector_xy = conn
        elif crosses and on_road:
            # On road, with the route starting only across grass (across a median, a parallel road) and no road connection: don't produce a path through grass
            return done(f"route_across_terrain({res.start_gap_m:.0f}m)"), faint is not None
        else:
            xy = np.vstack([[0.0, 0.0], xy])  # the route starts from the ego car (the small piece hidden by the arrow and trimmed off is filled with a straight line)
        path_px = np.vstack([[self.arrow_w[0], self.arrow_w[1]], path_px])  # for overlay
        route = _resample(xy, c.resample_m)
        s = _arclen(route)
        L = float(s[-1])
        if L < c.min_route_len_m:
            # Only a short piece is visible (e.g. the route starts behind the car and loops around before the main road): report the direction of its end so the upper layer turns toward it
            if L > 1.0:
                res.approach_xy = (float(route[-1, 0]), float(route[-1, 1]))
            return done(f"route_too_short({L:.0f}m)"), faint is not None
        res.route_xy = route
        res.route_len_m = L
        # Frame pixel coordinates for overlay
        rp = _resample(path_px, max(1.0, c.resample_m / self.mpp))
        res.route_px = np.stack([x0 + rp[:, 0] / self.scale, y0 + rp[:, 1] / self.scale], axis=1)

        # Look-ahead bearings
        pn = _point_at(route, s, c.near_m)
        res.heading_err_rad = float(math.atan2(pn[1], pn[0]))
        if L >= 0.5 * c.far_m:
            pf = _point_at(route, s, c.far_m)
            res.heading_err_far_rad = float(math.atan2(pf[1], pf[0]))
        # Near tangent and curvature
        wnd = max(c.tangent_window_m, 2.0 * self.mpp)
        sa, sb = max(0.0, c.near_m - wnd), min(L, c.near_m + wnd)
        a, b = _point_at(route, s, sa), _point_at(route, s, sb)
        res.route_dir_rad = float(math.atan2(b[1] - a[1], b[0] - a[0]))
        # Curvature and turns use only the actually traced route: the fill line from the ego car to the route start (a diagonal when the route is drawn in the lane center and the ego car is in the next lane) doesn't count
        # Route shape inside the arrow fill area is synthesized and doesn't count either
        s_skip = max(float(np.hypot(xy[1, 0], xy[1, 1])), (self.arrow_fill_px + 0.5 * self.width_px) * self.mpp)
        i_first = int(np.searchsorted(s, s_skip + 0.5 * c.resample_m))
        if len(route) - i_first >= 4:
            self._turns(res, route[i_first:], s[i_first:], wnd)
        res.confidence = self._confidence(res, width_ratio, area, mask)
        res.found = True
        res.ms = (time.perf_counter() - t0) * 1e3
        return res, faint is not None

    def _start_first(self, labels: np.ndarray, order: list[int], dmin: np.ndarray, stats: np.ndarray) -> tuple[list[int], list[int]]:
        """(components in the order to try, components that may be merged). The GPS line starts at the car; when the route turns back
        later, its way back runs past the car from border to border and may be the nearer one. 2026-12-19, opbridge_20261219_134042:
        following the way back led through the lane dividers onto the wrong carriageway."""
        # pins and icons at the border are smaller (0.5-0.6 squares of the line width; the start line has 4-7)
        near = [i for i in order if float(dmin[i]) * self.mpp <= self.cfg.max_start_gap_m and stats[i, cv2.CC_STAT_AREA] >= 3.0 * self.width_px**2]
        if len(near) < 2:
            return order, order

        def exits(i: int) -> int:
            """How many times the line leaves the minimap."""
            edge = ((labels == i) & (self.border_dt < 3.0)).astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(edge, connectivity=8)
            return sum(1 for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.5 * self.width_px)

        passing = [i for i in near if exits(i) >= 2]
        for i in near if passing else []:
            if i not in passing and exits(i) == 1:
                ys, xs = np.nonzero(labels == i)
                k = int(np.argmin(np.hypot(xs - self.arrow_w[0], ys - self.arrow_w[1])))
                if self.border_dt[ys[k], xs[k]] >= 2.0 * self.width_px:  # its near end lies inside the minimap: the start
                    # never merged with the way back either: close together they became a U-turn in the middle of the road
                    return [i, *(j for j in order if j != i)], [j for j in order if j not in passing]
        return order, order

    def _trace_component(self, labels: np.ndarray, best: int, cand: list[int], fwd) -> str | tuple:
        """Trace the route center line starting from component best (merging nearby components, filling gaps); failure -> reason string,
        success -> (route mask, trace mask, area, center-line pixels, line width ratio)."""
        c = self.cfg
        sel = labels == best
        # Merge nearby components cut off by icons (at most two passes)
        cand_set = set(cand) - {best}
        for _ in range(2):
            if not cand_set:
                break
            near = cv2.dilate(sel.astype(np.uint8), self.k_merge) > 0
            touch = set(np.unique(labels[near & (labels > 0)]).tolist()) & cand_set
            if not touch:
                break
            sel |= np.isin(labels, list(touch))
            cand_set -= touch
        route_mask = sel.astype(np.uint8) * 255
        if len(set(np.unique(labels[sel]).tolist())) > 1 and self.k_merge is not None:
            # Several pieces merged: fill the gaps between them (overpasses and footbridges drawn over the navigation line cut it into pieces;
            # without filling, the skeleton only traces the small piece nearest the arrow -> judged "not line-like". 2026-11-21 run 47:
            # truck under an interstate bridge, route plainly visible but unreadable for 60 s)
            route_mask = cv2.morphologyEx(route_mask, cv2.MORPH_CLOSE, self.k_merge)
        # Small icons on the route punch holes in the line band (the skeleton would detour through a thin gap beside them) -> fill small holes enclosed by the route
        route_mask = self._fill_holes(route_mask, max_area=4.0 * self.width_px * self.width_px)

        # The arrow is drawn over the route and thin leftovers on both sides make the skeleton branch -> fill route pixels near the arrow with their convex hull (plugs the arrow gap)
        trace_mask = route_mask
        if self.arrow_fill_px >= 1:
            ax, ay = self.arrow_w
            r = self.arrow_fill_px
            yy, xx = np.nonzero(route_mask[max(0, int(ay - r)) : int(ay + r) + 1, max(0, int(ax - r)) : int(ax + r) + 1])
            if len(yy) >= 3:
                xx = xx + max(0, int(ax - r))
                yy = yy + max(0, int(ay - r))
                inside = np.hypot(xx - ax, yy - ay) <= r
                if np.count_nonzero(inside) >= 3:
                    hull = cv2.convexHull(np.stack([xx[inside], yy[inside]], axis=1).astype(np.int32))
                    trace_mask = route_mask.copy()
                    cv2.fillConvexPoly(trace_mask, hull, 255)
        area = float(np.count_nonzero(trace_mask))

        # Skeleton and route tracing
        hint = self.arrow_w
        if c.method == "thin" and self.has_thinning:
            # Thin only within the route's bounding rectangle (saves time; thinning cost is proportional to area)
            bx, by, bw, bh = cv2.boundingRect(trace_mask)
            x0b, y0b = max(0, bx - 1), max(0, by - 1)
            x1b, y1b = min(trace_mask.shape[1], bx + bw + 1), min(trace_mask.shape[0], by + bh + 1)
            sk_sub = cv2.ximgproc.thinning(trace_mask[y0b:y1b, x0b:x1b])
            sk_len = float(np.count_nonzero(sk_sub))
            path_px = _trace_skeleton(sk_sub, (hint[0] - x0b, hint[1] - y0b), fwd, min_branch_px=2.0 * self.width_px)
            if path_px is not None:
                path_px = path_px + np.array([x0b, y0b], np.float64)
                if c.trace_from_start:
                    path_px = self._from_start(sk_sub, (x0b, y0b), path_px, fwd)
        else:
            sk_len = 0.0
            path_px = _trace_rows(trace_mask, hint, max_jump=1.5 * self.width_px) if c.heading_up else None
        if path_px is None or len(path_px) < 2:
            return "trace_failed"
        if sk_len <= 0:
            sk_len = float(_arclen(path_px)[-1])
        width_ratio = area / max(sk_len, 1.0) / self.width_px
        if not (c.min_width_ratio <= width_ratio <= c.max_width_ratio):
            return f"not_line_like(w×{width_ratio:.2f})"
        return route_mask, trace_mask, area, path_px, width_ratio

    def _from_start(self, sk: np.ndarray, off: tuple[int, int], path_px: np.ndarray, fwd) -> np.ndarray:
        """The route turns back within the minimap: the point of the line nearest to the car may lie on the way back, and the trace
        then runs backwards to the start. If the start is ahead of or beside the car, trace from there. 2026-12-19,
        opbridge_20261219_141321: on the wrong carriageway, with the start of the line 8 m to the right, the route seemed fine."""
        x0, y0 = off
        q = _line_start(sk, self.border_dt[y0 : y0 + sk.shape[0], x0 : x0 + sk.shape[1]], 2.0 * self.width_px)
        if q is None:
            return path_px
        q = q + np.array([x0, y0], np.float64)
        gap = np.hypot(q[:, 0] - self.arrow_w[0], q[:, 1] - self.arrow_w[1])
        k = int(np.argmin(gap))
        before_m = float(_arclen(q[: k + 1])[-1]) * self.mpp if k else 0.0  # route between its start and the point next to the car
        ahead_m = float((q[0, 0] - self.arrow_w[0]) * fwd[0] + (q[0, 1] - self.arrow_w[1]) * fwd[1]) * self.mpp
        if before_m < self.cfg.back_min_m or ahead_m < -3.0 or gap[0] * self.mpp > self.cfg.back_start_max_m:
            return path_px
        return q

    def _turns(self, res: MinimapResult, route: np.ndarray, s: np.ndarray, wnd: float) -> None:
        """Tangent direction along the route; curvature from the direction change within a fixed arc-length window (more stable than per-point derivatives, especially at 1.5 m per pixel at 720p).
        Deviation from the start direction above the threshold, sustained, with a small enough equivalent radius -> turn ahead (junction-style)."""
        c = self.cfg
        n = len(route)
        k = max(1, int(round(0.5 * wnd / c.resample_m)))
        if n < 2 * k + 2:
            return
        ar = np.arange(n)
        d = route[np.clip(ar + k, 0, n - 1)] - route[np.clip(ar - k, 0, n - 1)]
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        m = max(1, int(round(0.5 * c.curv_window_m / c.resample_m)))
        i0, i1 = np.clip(ar - m, 0, n - 1), np.clip(ar + m, 0, n - 1)
        kap = (th[i1] - th[i0]) / np.maximum(s[i1] - s[i0], 1e-6)
        res.curvature = float(np.interp(c.near_m, s, kap))
        prev = s <= c.curv_preview_m
        if np.any(prev):
            j = int(np.argmax(np.abs(kap[prev])))
            res.curvature_ahead = float(kap[prev][j])
        ref_end = max(1, int(np.searchsorted(s, min(8.0, 0.25 * s[-1]))))
        th_ref = float(np.mean(th[: ref_end + 1]))
        dth = th - th_ref
        thr = math.radians(c.turn_angle_deg)
        search = s <= c.turn_search_m
        hit = np.flatnonzero(search & (np.abs(dth) > thr))
        if len(hit) == 0:
            return
        i_hit = int(hit[0])
        sign = 1.0 if dth[i_hit] > 0 else -1.0
        # Total turn angle: max deflection in the same direction within 35 m after the hit point
        after = (s >= s[i_hit]) & (s <= s[i_hit] + 35.0)
        total = float(np.max(sign * dth[after])) * sign
        # Persistence: the direction turn_persist_m after the hit must still be off to the same side (rules out local jitter around icons)
        s_chk = min(float(s[i_hit]) + c.turn_persist_m, float(s[-1]))
        if s_chk - float(s[i_hit]) >= 0.5 * c.turn_persist_m:
            d_chk = float(np.interp(s_chk, s, dth))
            if sign * d_chk < 0.6 * thr:
                return
        # Turn position: where the deflection reaches half the total angle; equivalent radius: arc length between 10% -> 90% deflection / 0.8·total angle
        sd = sign * dth
        a_tot = abs(total)
        j = i_hit
        while j > 0 and sd[j] > 0.5 * a_tot:
            j -= 1
        ja = j
        while ja > 0 and sd[ja] > 0.1 * a_tot:
            ja -= 1
        jb = j
        while jb < n - 1 and sd[jb] < 0.9 * a_tot:
            jb += 1
        radius = float(max(s[jb] - s[ja], 1e-3) / (0.8 * a_tot))
        res.turn_angle_rad = total
        res.turn_radius_m = radius
        if radius <= c.turn_max_radius_m:
            res.turn_ahead = int(sign)
            res.turn_distance_m = float(s[j])

    def _confidence(self, res: MinimapResult, width_ratio: float, area: float, color_mask: np.ndarray) -> float:
        c = self.cfg
        c_len = min(1.0, res.route_len_m / 60.0) ** 0.5
        c_gap = max(0.0, 1.0 - (res.start_gap_m or 0.0) / c.max_start_gap_m) ** 0.5
        c_w = max(0.0, 1.0 - abs(math.log(max(width_ratio, 1e-3))) / math.log(c.max_width_ratio))
        total = float(np.count_nonzero(color_mask))
        c_clutter = min(1.0, area / total) if total > 0 else 0.0
        c_tmp = 1.0
        if self._prev_heading is not None and res.heading_err_rad is not None:
            c_tmp = math.exp(-abs(res.heading_err_rad - self._prev_heading) / 0.35)
        self._prev_heading = res.heading_err_rad
        conf = c_len * c_gap * (0.4 + 0.6 * c_w) * (0.6 + 0.4 * c_clutter) * (0.7 + 0.3 * c_tmp)
        return float(min(1.0, max(0.0, conf)))

    # ------------------------------------------------------------ overlay
    def draw(self, img: np.ndarray, res: MinimapResult) -> np.ndarray:
        x0, y0, x1, y1 = res.roi_px
        if x1 <= x0:
            return img
        col = (0, 255, 0) if res.found else (0, 0, 255)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, 1)
        ax, ay = res.arrow_px
        cv2.circle(img, (int(round(ax)), int(round(ay))), 3, (255, 255, 255), -1)
        if res.found and res.route_px is not None:
            pts = np.round(res.route_px).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (0, 255, 0), 1, cv2.LINE_AA)
            for sm, cc in ((self.cfg.near_m, (0, 255, 255)), (self.cfg.far_m, (255, 128, 0))):
                p = self._route_px_at(res, sm)
                if p is not None:
                    cv2.circle(img, p, 3, cc, -1)
            if res.turn_ahead and res.turn_distance_m is not None:
                p = self._route_px_at(res, res.turn_distance_m)
                if p is not None:
                    cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 2)
        txt = self.summary(res)
        cv2.putText(img, txt, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        return img

    @staticmethod
    def summary(res: MinimapResult) -> str:
        if not res.found:
            return f"MM -- {res.reason}"
        hn = math.degrees(res.heading_err_rad or 0.0)
        t = f"MM h{hn:+.0f}"
        if res.heading_err_far_rad is not None:
            t += f"/{math.degrees(res.heading_err_far_rad):+.0f}"
        if res.turn_ahead:
            t += f" {'L' if res.turn_ahead > 0 else 'R'}{abs(math.degrees(res.turn_angle_rad or 0)):.0f}@{res.turn_distance_m:.0f}m"
        return t + f" c{res.confidence:.2f}"

    def _route_px_at(self, res: MinimapResult, s_m: float) -> tuple[int, int] | None:
        if res.route_px is None or res.route_xy is None or len(res.route_px) < 2:
            return None
        frac = min(1.0, max(0.0, s_m / max(res.route_len_m, 1e-6)))
        sp = _arclen(res.route_px)
        p = _point_at(res.route_px, sp, frac * sp[-1])
        return int(round(p[0])), int(round(p[1]))


# ====================================================================== synthetic pictures (demos for tests and tuning tools)
def render_demo_frame(
    route_xy: np.ndarray | None,
    width: int = 1280,
    height: int = 720,
    cfg: MinimapConfig | None = None,
    heading_map_rad: float = 0.0,
    route_bgr: tuple[int, int, int] = (200, 64, 255),
    route_alpha: float = 1.0,
    draw_hud: bool = True,
    draw_arrow: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Draw a simulator-style picture: background noise + rounded minimap at bottom left (dark background, gray roads) + pink route + white arrow.

    route_xy: route polyline in ego coordinates (meters); heading_map_rad: car heading on a north-up minimap (counterclockwise positive).
    With heading_up set, heading_map_rad should be 0.
    """
    cfg = cfg or MinimapConfig()
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 140, (height // 8 + 1, width // 8 + 1, 3), dtype=np.uint8)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    if not draw_hud:
        return img
    x0 = int(round(cfg.roi[0] * width))
    y0 = int(round(cfg.roi[1] * height))
    x1 = int(round(cfg.roi[2] * width))
    y1 = int(round(cfg.roi[3] * height))
    rw, rh = x1 - x0, y1 - y0
    layer = np.full((rh, rw, 3), (58, 52, 46), np.uint8)
    # Gray road grid (rotated with the map orientation)
    mpp = cfg.m_per_px * cfg.ref_height / height
    ax, ay = cfg.arrow_xy[0] * rw, cfg.arrow_xy[1] * rh
    f = np.array([-math.sin(heading_map_rad), -math.cos(heading_map_rad)])
    left = np.array([f[1], -f[0]])
    road_w = max(1, int(round(0.006 * height)))
    for k in range(-6, 7):
        for a, b in (((k * 60.0, -400.0), (k * 60.0, 400.0)), ((-400.0, k * 60.0), (400.0, k * 60.0))):
            p = np.array([ax, ay]) + (a[0] * f + a[1] * left) / mpp
            q = np.array([ax, ay]) + (b[0] * f + b[1] * left) / mpp
            cv2.line(layer, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), (105, 105, 105), road_w, cv2.LINE_AA)
    if route_xy is not None and len(route_xy) >= 2:
        r = np.asarray(route_xy, np.float64)
        pts = np.array([ax, ay]) + (r[:, :1] * f + r[:, 1:2] * left) / mpp
        lw = max(1, int(round(cfg.route_width_frac * height)))
        rl = layer.copy()
        cv2.polylines(rl, [np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)], False, route_bgr, lw, cv2.LINE_AA, shift=4)
        layer = cv2.addWeighted(rl, route_alpha, layer, 1.0 - route_alpha, 0.0)
    if draw_arrow:
        s = 0.018 * height
        tip = np.array([ax, ay]) + f * s
        bl = np.array([ax, ay]) - f * s * 0.7 + left * s * 0.75
        br = np.array([ax, ay]) - f * s * 0.7 - left * s * 0.75
        tri = np.round(np.array([tip, bl, br]) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(layer, [tri], (245, 245, 245), cv2.LINE_AA, shift=4)
    # Rounded-corner compositing
    m = np.zeros((rh, rw), np.uint8)
    rr = int(round(cfg.corner_radius_frac * min(rw, rh)))
    cv2.rectangle(m, (rr, 0), (rw - 1 - rr, rh - 1), 255, -1)
    cv2.rectangle(m, (0, rr), (rw - 1, rh - 1 - rr), 255, -1)
    for cx, cy in ((rr, rr), (rw - 1 - rr, rr), (rr, rh - 1 - rr), (rw - 1 - rr, rh - 1 - rr)):
        cv2.circle(m, (cx, cy), rr, 255, -1)
    sub = img[y0:y1, x0:x1]
    sub[m > 0] = layer[m > 0]
    return img


def demo_route(kind: str = "right_turn") -> np.ndarray:
    """Demo routes (ego coordinates, meters): straight / left_curve / right_turn / left_turn."""
    if kind == "straight":
        x = np.linspace(0.0, 200.0, 101)
        return np.stack([x, np.zeros_like(x)], axis=1)
    if kind == "left_curve":
        R = 120.0
        t = np.linspace(0.0, 1.6, 120)
        return np.stack([R * np.sin(t), R * (1 - np.cos(t))], axis=1)
    sgn = -1.0 if kind == "right_turn" else 1.0
    R, d0 = 12.0, 60.0
    a = np.linspace(0.0, math.pi / 2, 30)
    straight = np.stack([np.linspace(0.0, d0, 31), np.zeros(31)], axis=1)
    arc = np.stack([d0 + R * np.sin(a), sgn * R * (1 - np.cos(a))], axis=1)
    out = np.stack([np.full(41, d0 + R), sgn * (R + np.linspace(0.0, 120.0, 41))], axis=1)
    return np.concatenate([straight, arc[1:], out[1:]])
