"""Pinhole camera: intrinsics/extrinsics, projection, near-plane clipping and ground homography for the chase / hood cameras.

World coordinates: x east, y north, z up (meters); camera coordinates: X right, Y down, Z forward (OpenCV convention).
Defaults follow docs/ARCHITECTURE.md, "Simulator HUD and camera defaults".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    """Camera placement. forward: camera position fore/aft relative to the body center (+ forward); negative for the chase camera."""

    mode: str
    hfov_deg: float
    height: float
    pitch_deg: float  # pitch (positive down)
    forward: float
    yaw_tau_s: float  # yaw follow lag (the GTA chase camera's "half-beat delay"; 0 = rigidly fixed)

    @staticmethod
    def chase() -> "CameraSpec":
        """Chase camera: 6.0 m behind the car, 2.2 m above ground, 8 deg pitch down, 70 deg HFOV, slight yaw lag."""
        return CameraSpec("chase", 70.0, 2.2, 8.0, -6.0, 0.25)

    @staticmethod
    def hood(car_length: float = 4.6) -> "CameraSpec":
        """Hood camera: at the front of the car, 1.2 m above ground, 0 deg pitch, 60 deg HFOV, rigidly fixed to the body."""
        return CameraSpec("hood", 60.0, 1.2, 0.0, 0.5 * car_length, 0.0)

    @staticmethod
    def by_name(name: str, car_length: float = 4.6) -> "CameraSpec":
        """chase | hood, with optional overrides: chase:h=3.1,back=9.6,pitch=9.3,hfov=70,tau=0.25 (GTA6 chase camera geometry)."""
        import dataclasses

        base, _, opts = name.partition(":")
        if base == "chase":
            spec = CameraSpec.chase()
        elif base == "hood":
            spec = CameraSpec.hood(car_length)
        else:
            raise ValueError(f"unknown camera mode: {name} (chase|hood[:h=,back=,pitch=,hfov=,tau=])")
        keys = {"h": "height", "back": "forward", "pitch": "pitch_deg", "hfov": "hfov_deg", "tau": "yaw_tau_s"}
        kw = {}
        for item in filter(None, opts.split(",")):
            k, _, v = item.partition("=")
            if k.strip() not in keys:
                raise ValueError(f"unknown camera parameter {k} (available: {', '.join(keys)})")
            val = float(v)
            kw[keys[k.strip()]] = -val if k.strip() == "back" else val
        return dataclasses.replace(spec, **kw) if kw else spec


class Camera:
    """Pinhole camera with fixed intrinsics and extrinsics updated every frame."""

    def __init__(self, spec: CameraSpec, width: int, height: int) -> None:
        self.spec = spec
        self.width, self.height = width, height
        self.f = (width / 2.0) / math.tan(math.radians(spec.hfov_deg) / 2.0)
        self.cx, self.cy = width / 2.0, height / 2.0
        self.h = spec.height
        th = math.radians(spec.pitch_deg)
        self.sin_t, self.cos_t = math.sin(th), math.cos(th)
        self.set_pose(0.0, 0.0, 0.0)

    # ---------------- intrinsics ----------------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    @property
    def horizon_v(self) -> float:
        """Image row of the horizon (no roll -> horizontal line)."""
        return self.cy - self.f * self.sin_t / self.cos_t

    def row_ground_distance(self, v: np.ndarray | float) -> np.ndarray:
        """Ground "distance ahead" for image row v (along the camera yaw; inf above the horizon)."""
        v = np.asarray(v, dtype=np.float64)
        ang = np.arctan((v - self.cy) / self.f) + math.atan2(self.sin_t, self.cos_t)  # angle below horizontal
        with np.errstate(divide="ignore"):
            return np.where(ang > 1e-6, self.h / np.tan(np.maximum(ang, 1e-6)), np.inf)

    def row_for_distance(self, dist: float) -> float:
        """Image row for a ground distance ahead dist."""
        ang = math.atan2(self.h, dist) - math.atan2(self.sin_t, self.cos_t)
        return self.cy + self.f * math.tan(ang)

    # ---------------- extrinsics ----------------
    def set_pose(self, x: float, y: float, yaw: float) -> None:
        """Camera position (ground projection x, y; height fixed at spec.height) and yaw."""
        self.px, self.py, self.yaw = x, y, yaw
        self.cos_y, self.sin_y = math.cos(yaw), math.sin(yaw)

    def to_cam(self, x, y, z=0.0):
        """World points (array or scalar) -> camera coordinates (X, Y, Z)."""
        dx = x - self.px
        dy = y - self.py
        dz = z - self.h
        a = dx * self.cos_y + dy * self.sin_y  # forward
        b = -dx * self.sin_y + dy * self.cos_y  # left
        return -b, -a * self.sin_t - dz * self.cos_t, a * self.cos_t - dz * self.sin_t

    def dir_to_cam(self, dx, dy, dz=0.0):
        """World direction vectors (no translation) -> camera coordinates."""
        a = dx * self.cos_y + dy * self.sin_y
        b = -dx * self.sin_y + dy * self.cos_y
        return -b, -a * self.sin_t - dz * self.cos_t, a * self.cos_t - dz * self.sin_t

    def forward_dist(self, x, y):
        """Ground distance ahead of world points along the camera yaw."""
        return (x - self.px) * self.cos_y + (y - self.py) * self.sin_y

    def project(self, X, Y, Z):
        """Camera coordinates -> pixels (caller must ensure Z > 0)."""
        return self.cx + self.f * X / Z, self.cy + self.f * Y / Z

    def project_world(self, x, y, z=0.0):
        X, Y, Z = self.to_cam(x, y, z)
        u, v = self.project(X, Y, Z)
        return u, v, Z

    def ground_homography(self) -> np.ndarray:
        """3x3 G: homogeneous ground coordinates (x, y, 1) -> homogeneous pixels. Use inv(G) for image -> ground."""
        c, s = self.cos_y, self.sin_y
        # a = c·x + s·y + a0; X = s·x − c·y + x0
        a_row = np.array([c, s, -(c * self.px + s * self.py)])
        x_row = np.array([s, -c, -s * self.px + c * self.py])
        y_row = -self.sin_t * a_row + np.array([0.0, 0.0, self.h * self.cos_t])
        z_row = self.cos_t * a_row + np.array([0.0, 0.0, self.h * self.sin_t])
        A = np.stack([x_row, y_row, z_row])
        return self.K @ A

    def describe(self) -> dict:
        return {
            "mode": self.spec.mode,
            "width": self.width,
            "height": self.height,
            "fx": self.f,
            "fy": self.f,
            "cx": self.cx,
            "cy": self.cy,
            "hfov_deg": self.spec.hfov_deg,
            "cam_height_m": self.spec.height,
            "pitch_down_deg": self.spec.pitch_deg,
            "forward_of_car_center_m": self.spec.forward,
            "horizon_v": self.horizon_v,
        }


def clip_polygon(P: np.ndarray, coef: tuple[float, float, float, float]) -> np.ndarray | None:
    """Sutherland-Hodgman: clip a polygon against a single plane a*X + b*Y + c*Z + d >= 0.

    P has shape (3, N) (camera coordinates). Returns the original array if fully inside; None if fully outside.
    Clipping a non-convex polygon may leave degenerate edges along the clip line; with even-odd fill this doesn't affect the result.
    """
    a, b, c, d = coef
    g = a * P[0] + b * P[1] + c * P[2] + d
    inside = g >= 0.0
    if inside.all():
        return P
    if not inside.any():
        return None
    gn = np.roll(g, -1)
    cross = inside != np.roll(inside, -1)
    denom = np.where(cross, g - gn, 1.0)
    t = np.where(cross, g / denom, 0.0)
    Pn = np.roll(P, -1, axis=1)
    I = P + t * (Pn - P)
    cand = np.stack([P, I], axis=2).reshape(3, -1)
    mask = np.stack([inside, cross], axis=1).reshape(-1)
    out = cand[:, mask]
    return out if out.shape[1] >= 3 else None


def clip_planes(near: float, guard_tan: float) -> list[tuple[float, float, float, float]]:
    """Near plane Z >= near, plus left/right guard planes |X| <= guard_tan*Z (keeps pixel coordinates from growing too large)."""
    return [(0.0, 0.0, 1.0, -near), (-1.0, 0.0, guard_tan, 0.0), (1.0, 0.0, guard_tan, 0.0)]


def clip_all(P: np.ndarray, planes) -> np.ndarray | None:
    for pl in planes:
        P = clip_polygon(P, pl)
        if P is None:
            return None
    return P
