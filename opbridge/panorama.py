"""Chase camera → wide panorama anchored to the car's heading (windshield position, e.g.
120°): as the camera sweeps left and right, real frames are painted into the canvas.

Why: many driving models use a 120° wide-angle front camera; GTA6's chase camera is only 70°, and the game has no FOV or
first-person setting (2026-11-22: checked all 24 options under "Controls" and "Camera"). Reprojecting a single chase
frame to 120° gives 94% real ground (the camera is above and behind the car and sees the road on both sides), but above
the horizon only 11% of the sides is real; the rest is stretched edge pixels.
The camera orbits the car (right stick = look around), and the minimap arrow gives the car's heading relative to the camera
→ every frame's viewing direction is known, so it can be projected back onto a canvas in the car's frame.

Geometry (body frame: x forward, y left, z up, origin = ground under the body centre):
- The virtual camera is at (vx, 0, vh), horizontal FOV hfov, pitch 0.
- The chase camera orbits the body centre: at yaw phi (camera direction relative to the car's heading, left positive) it
  sits at Rz(phi)·(cam_x, 0), height cam_h, pitch cam_pitch. Minimap
  arrow (car heading relative to camera, right positive) = phi (deg).
- Pixels below the horizon: the ray's ground hit point, projected into the chase camera; above: direction only (far scene).
- Only pixels that land inside the chase frame and outside our own car box (ego rect) count as "real" and are written to the
  canvas; the rest keep the canvas's previous content.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# GTA6 HUD positions on the 1920×1080 frame (normalized): minimap +
# navigation prompt bottom left, wanted stars and icons top right
HUD_RECTS = ((0.0, 0.73, 0.19, 1.0), (0.90, 0.0, 1.0, 0.11))


@dataclass(frozen=True)
class PanoSpec:
    width: int = 640
    height: int = 360
    hfov_deg: float = 120.0
    vx: float = 1.0  # virtual camera this many metres ahead of the body centre (windshield)
    vh: float = 1.5
    cam_x: float = -9.6  # chase camera (at yaw 0) behind the body centre
    cam_h: float = 3.1
    cam_pitch_deg: float = 6.5
    cam_hfov_deg: float = 70.0
    src_w: int = 1920
    src_h: int = 1080


class Panorama:
    def __init__(self, spec: PanoSpec | None = None, ego_rect: tuple[float, float, float, float] = (0.40, 0.52, 0.60, 0.84)):
        self.s = spec or PanoSpec()
        s = self.s
        self.f = 0.5 * s.width / math.tan(math.radians(s.hfov_deg / 2))
        self.fs = 0.5 * s.src_w / math.tan(math.radians(s.cam_hfov_deg / 2))
        u, v = np.meshgrid(np.arange(s.width) + 0.5, np.arange(s.height) + 0.5)
        # ray (body frame): forward = 1, left = −a, up = −b
        a = (u - 0.5 * s.width) / self.f
        b = (v - 0.5 * s.height) / self.f
        self.dx, self.dy, self.dz = np.ones_like(a), -a, -b
        self.ground = self.dz < -1e-3
        with np.errstate(divide="ignore"):
            t = np.where(self.ground, -s.vh / self.dz, 0.0)
        self.gx = s.vx + t * self.dx  # ground point
        self.gy = t * self.dy
        self.ego_rect = ego_rect
        self.canvas = np.zeros((s.height, s.width, 3), np.uint8)
        self.age = np.full((s.height, s.width), 1e9, np.float32)  # time since each pixel was last updated (s)
        self.t_last: float | None = None
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def maps(self, phi_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera yaw phi (deg, left positive) → (map_x, map_y, valid) for remap. Cached per 0.5°."""
        key = int(round(phi_deg * 2))
        if key in self._cache:
            return self._cache[key]
        s = self.s
        phi = math.radians(key / 2.0)
        c, sn = math.cos(phi), math.sin(phi)
        # chase camera position (orbiting the body centre)
        px, py = c * s.cam_x, sn * s.cam_x
        # world → camera horizontal frame (camera forward = car heading rotated by phi)
        def to_cam(x, y):
            return c * x + sn * y, -sn * x + c * y

        gxc, gyc = to_cam(self.gx - px, self.gy - py)
        gzc = -s.cam_h * np.ones_like(gxc)
        dxc, dyc = to_cam(self.dx, self.dy)
        X = np.where(self.ground, gxc, dxc)
        Y = np.where(self.ground, gyc, dyc)
        Z = np.where(self.ground, gzc, self.dz)
        # pitch: tilt the camera's forward axis down by pitch
        p = math.radians(s.cam_pitch_deg)
        fwd = X * math.cos(p) - Z * math.sin(p)
        down = -(X * math.sin(p) + Z * math.cos(p))
        right = -Y
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = self.fs * right / fwd + 0.5 * s.src_w
            mv = self.fs * down / fwd + 0.5 * s.src_h
        # Sky above the top edge of the chase frame: extend the frame's top row (sky) upwards, otherwise the top half of the
        # panorama is one big black block (measured 2026-11-22: the model kept saying "stop to avoid a collision")
        sky_clamp = ~self.ground & (fwd > 0.1) & (mu >= 0) & (mu <= s.src_w - 1) & (mv < 0)
        mv = np.where(sky_clamp, 0.0, mv)
        ok = (fwd > 0.1) & (mu >= 0) & (mu <= s.src_w - 1) & (mv >= 0) & (mv <= s.src_h - 1)
        def in_rect(r):
            x0, y0, x1, y1 = r
            return (mu >= x0 * s.src_w) & (mu <= x1 * s.src_w) & (mv >= y0 * s.src_h) & (mv <= y1 * s.src_h)

        bad = in_rect(self.ego_rect)
        for r in HUD_RECTS:  # minimap, wanted stars, navigation prompt: not part of the scene
            bad |= in_rect(r)
        valid = ok & ~bad
        mx = np.where(valid, mu, -1).astype(np.float32)
        my = np.where(valid, mv, -1).astype(np.float32)
        out = (mx, my, valid)
        if len(self._cache) > 400:
            self._cache.clear()
        self._cache[key] = out
        return out

    def update(self, t: float, bgr: np.ndarray, phi_deg: float) -> np.ndarray:
        """One chase frame (BGR, src_w×src_h) + camera yaw → update the canvas and return it (BGR)."""
        import cv2

        mx, my, valid = self.maps(phi_deg)
        img = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        dt = 0.0 if self.t_last is None else max(0.0, t - self.t_last)
        self.t_last = t
        self.age += dt
        self.canvas[valid] = img[valid]
        self.age[valid] = 0.0
        return self.canvas

    def fresh_fraction(self, max_age_s: float = 2.0) -> float:
        """Fraction of pixels updated within the last max_age_s (how much of the panorama is fresh real imagery)."""
        return float(np.mean(self.age <= max_age_s))


def coverage(phi_deg: float, spec: PanoSpec | None = None) -> float:
    """Fraction of the panorama covered by one chase frame at yaw phi."""
    return float(np.mean(Panorama(spec).maps(phi_deg)[2]))
