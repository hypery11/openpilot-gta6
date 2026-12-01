"""Shared pinhole camera model: intrinsics (from horizontal FOV and resolution), extrinsics (height, pitch, position),
and projection both ways between image and ground (the z = 0 plane).

Coordinate conventions (see docs/ARCHITECTURE.md):
- Ego coordinates: x forward, y left, z up (meters), origin at the ground projection of the ego center.
- Camera coordinates (OpenCV convention): X right, Y down, Z forward along the optical axis.
- Image coordinates: u right, v down (pixels).

Defaults match the simulator's chase camera: 6.0 m behind the car, 2.2 m above ground, 8° pitch down, 70° horizontal FOV.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera. All derived matrices are computed at construction; use `replace()` to change parameters."""

    width: int = 1280
    height: int = 720
    hfov_deg: float = 70.0
    cam_height_m: float = 2.2  # camera height above ground
    pitch_deg: float = 8.0  # pitch, positive down
    x_m: float = -6.0  # camera position in ego coordinates (negative = behind the car)
    y_m: float = 0.0
    yaw_deg: float = 0.0  # camera yaw relative to the car heading (left positive); can be updated live as the chase camera swings with steering
    cx: float | None = None  # principal point; None = image center
    cy: float | None = None

    # Derived values (excluded from comparison)
    fx: float = field(init=False, repr=False, compare=False)
    fy: float = field(init=False, repr=False, compare=False)
    K: np.ndarray = field(init=False, repr=False, compare=False)
    R: np.ndarray = field(init=False, repr=False, compare=False)  # ego -> camera rotation (rows = camera axes in ego coordinates)
    C: np.ndarray = field(init=False, repr=False, compare=False)  # camera center (ego coordinates)

    def __post_init__(self) -> None:
        fx = (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
        cx = self.width / 2.0 if self.cx is None else float(self.cx)
        cy = self.height / 2.0 if self.cy is None else float(self.cy)
        K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]])
        th, ps = math.radians(self.pitch_deg), math.radians(self.yaw_deg)
        f = np.array([math.cos(th) * math.cos(ps), math.cos(th) * math.sin(ps), -math.sin(th)])
        r = np.array([math.sin(ps), -math.cos(ps), 0.0])
        d = np.cross(f, r)
        R = np.stack([r, d, f])
        C = np.array([self.x_m, self.y_m, self.cam_height_m])
        for k, v in (("fx", fx), ("fy", fx), ("K", K), ("R", R), ("C", C)):
            object.__setattr__(self, k, v)
        object.__setattr__(self, "_cx", cx)
        object.__setattr__(self, "_cy", cy)

    # ------------------------------------------------------------ construction helpers
    @classmethod
    def sim_chase(cls, width: int = 1280, height: int = 720) -> "CameraModel":
        """Simulator chase camera (ARCHITECTURE.md)."""
        return cls(width=width, height=height, hfov_deg=70.0, cam_height_m=2.2, pitch_deg=8.0, x_m=-6.0)

    @classmethod
    def sim_hood(cls, width: int = 1280, height: int = 720) -> "CameraModel":
        """Simulator hood camera (optional): 1.2 m above ground, at the front of the car, 0° pitch, 60° horizontal FOV.
        This view can't see the ego car; pair it with EgoCarBox(enabled=False)."""
        return cls(width=width, height=height, hfov_deg=60.0, cam_height_m=1.2, pitch_deg=0.0, x_m=2.3)

    def replace(self, **kw: Any) -> "CameraModel":
        return replace(self, **kw)

    def scaled(self, width: int, height: int) -> "CameraModel":
        """Same camera, scaled image (FOV unchanged, principal point scaled proportionally)."""
        sx, sy = width / self.width, height / self.height
        cx = None if self.cx is None else self.cx * sx
        cy = None if self.cy is None else self.cy * sy
        return replace(self, width=int(width), height=int(height), cx=cx, cy=cy)

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraModel":
        names = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in d.items() if k in names})

    # ------------------------------------------------------------ basic quantities
    @property
    def principal(self) -> tuple[float, float]:
        return self._cx, self._cy  # type: ignore[attr-defined]

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.height / 2.0) / self.fy))

    def horizon_v(self) -> float:
        """Image row of the horizon (a horizontal line when there is no roll)."""
        return self.principal[1] - self.fy * math.tan(math.radians(self.pitch_deg))

    @staticmethod
    def pitch_from_horizon(v_horizon: float, height: int, hfov_deg: float, width: int) -> float:
        """For calibration: derive pitch (degrees, positive down) from the horizon row measured on screen."""
        fy = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return math.degrees(math.atan((height / 2.0 - v_horizon) / fy))

    # ------------------------------------------------------------ projection
    def ego_to_cam(self, pts: np.ndarray) -> np.ndarray:
        """(N, 3) ego coordinates -> (N, 3) camera coordinates."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        return (p - self.C) @ self.R.T

    def project(self, pts: np.ndarray, z_min: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) ego coordinates -> (N, 2) pixel uv and valid (in front of the camera)."""
        pc = self.ego_to_cam(pts)
        z = pc[:, 2]
        valid = z > z_min
        zs = np.where(valid, z, 1.0)
        cx, cy = self.principal
        uv = np.stack([self.fx * pc[:, 0] / zs + cx, self.fy * pc[:, 1] / zs + cy], axis=1)
        return uv, valid

    def ground_to_image(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) ground points (ego coordinates, z = 0) -> (N, 2) pixels and valid."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return self.project(np.concatenate([p, np.zeros((len(p), 1))], axis=1))

    def pixel_rays(self, uv: np.ndarray) -> np.ndarray:
        """(N, 2) pixels -> (N, 3) ray directions in ego coordinates (not normalized)."""
        q = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        cx, cy = self.principal
        rc = np.stack([(q[:, 0] - cx) / self.fx, (q[:, 1] - cy) / self.fy, np.ones(len(q))], axis=1)
        return rc @ self.R

    def image_to_ground(self, uv: np.ndarray, max_range_m: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) pixels -> (N, 2) ground points (ego coordinates) and valid (ray points down and is within max_range)."""
        rays = self.pixel_rays(uv)
        rz = rays[:, 2]
        valid = rz < -1e-9
        t = np.where(valid, -self.C[2] / np.where(valid, rz, -1.0), 0.0)
        pts = self.C[None, :2] + t[:, None] * rays[:, :2]
        dist = np.hypot(pts[:, 0] - self.C[0], pts[:, 1] - self.C[1])
        valid &= dist < max_range_m
        return pts, valid

    def ground_maps(self, max_range_m: float = 1e4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ground coordinates (gx, gy) for every pixel (float32, ego coordinates) and valid (ray points down). Used for synthetic images and IPM."""
        us, vs = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        g, ok = self.image_to_ground(np.stack([us.ravel(), vs.ravel()], axis=1), max_range_m=max_range_m)
        shp = (self.height, self.width)
        return g[:, 0].reshape(shp).astype(np.float32), g[:, 1].reshape(shp).astype(np.float32), ok.reshape(shp)

    # ------------------------------------------------------------ homography
    def H_ground_to_image(self) -> np.ndarray:
        """3x3 homography: ground (x, y, 1) -> homogeneous image coordinates."""
        t = -self.R @ self.C
        M = np.stack([self.R[:, 0], self.R[:, 1], t], axis=1)
        return self.K @ M

    def H_image_to_ground(self) -> np.ndarray:
        return np.linalg.inv(self.H_ground_to_image())

    def bev(self, x_range: tuple[float, float], y_range: tuple[float, float], res_x: float, res_y: float) -> "BEVGrid":
        """Bird's-eye grid (inverse perspective mapping). x_range = (near, far), y_range = (right, left), in meters."""
        return BEVGrid(self, x_range, y_range, res_x, res_y)


@dataclass
class BEVGrid:
    """Bird's-eye view: row 0 = farthest (x_max), x decreases downward; column 0 = leftmost (y_max), y decreases to the right."""

    cam: CameraModel
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    res_x: float
    res_y: float

    def __post_init__(self) -> None:
        self.x_min, self.x_max = float(self.x_range[0]), float(self.x_range[1])
        self.y_min, self.y_max = float(self.y_range[0]), float(self.y_range[1])
        self.rows = int(round((self.x_max - self.x_min) / self.res_x))
        self.cols = int(round((self.y_max - self.y_min) / self.res_y))
        # BEV pixel (c, r, 1) -> ground (x, y, 1), using pixel centers
        A = np.array(
            [
                [0.0, -self.res_x, self.x_max - 0.5 * self.res_x],
                [-self.res_y, 0.0, self.y_max - 0.5 * self.res_y],
                [0.0, 0.0, 1.0],
            ]
        )
        self.A = A
        self.H_bev_to_image = self.cam.H_ground_to_image() @ A

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    def warp(self, img: np.ndarray, interp: int | None = None, border_value: int = 0) -> np.ndarray:
        import cv2

        flags = (cv2.INTER_LINEAR if interp is None else interp) | cv2.WARP_INVERSE_MAP
        return cv2.warpPerspective(
            img, self.H_bev_to_image, (self.cols, self.rows), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=border_value,
        )

    def valid_mask(self, image_valid: np.ndarray | None = None) -> np.ndarray:
        """BEV pixels where "ground is visible": below the horizon, inside the picture, and (optionally) where the image mask is true."""
        import cv2

        h, w = self.cam.height, self.cam.width
        src = np.full((h, w), 255, np.uint8) if image_valid is None else (image_valid > 0).astype(np.uint8) * 255
        m = self.warp(src, interp=cv2.INTER_NEAREST, border_value=0)
        # Grid points above (or too close to) the horizon are meaningless
        xs = self.x_of_row(np.arange(self.rows))
        ys = self.y_of_col(np.arange(self.cols))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        _, ok = self.cam.ground_to_image(np.stack([gx.ravel(), gy.ravel()], axis=1))
        m[~ok.reshape(self.rows, self.cols)] = 0
        return m

    def x_of_row(self, r: np.ndarray | float) -> np.ndarray:
        return self.x_max - (np.asarray(r, dtype=np.float64) + 0.5) * self.res_x

    def y_of_col(self, c: np.ndarray | float) -> np.ndarray:
        return self.y_max - (np.asarray(c, dtype=np.float64) + 0.5) * self.res_y

    def row_of_x(self, x: np.ndarray | float) -> np.ndarray:
        return (self.x_max - np.asarray(x, dtype=np.float64)) / self.res_x - 0.5

    def col_of_y(self, y: np.ndarray | float) -> np.ndarray:
        return (self.y_max - np.asarray(y, dtype=np.float64)) / self.res_y - 0.5


# ---------------------------------------------------------------- ego mask
@dataclass
class EgoCarBox:
    """Ego car shape: two boxes, the full-length body (up to hood height) + a shorter cabin (up to roof height).

    In the chase camera the ego car blocks the bottom center of the picture; the front is lower than the roof, so a single box would also hide the road 20-40 m ahead.
    """

    # Defaults match the simulator's ego car (opgta6/sim: length 4.6, width 1.9, height 1.45 m); adjust for GTA6 cars from the real picture
    length_m: float = 4.6
    width_m: float = 1.9
    height_m: float = 1.45  # roof height
    hood_height_m: float = 0.95  # body (hood, trunk) height
    cabin_rear_m: float = -1.45  # cabin rear edge (relative to body center)
    cabin_front_m: float = 1.05  # cabin front edge (top of the windshield)
    center_x_m: float = 0.0  # body center x in ego coordinates
    margin_m: float = 0.15  # outward margin on each side
    enabled: bool = True  # False for hood / first-person views (ego car not masked)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def project_box_polygon(
    cam: CameraModel,
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
    z_near: float = 0.1,
) -> np.ndarray | None:
    """Project a box in ego coordinates to its convex hull in the image (clipped at the Z = z_near plane first)."""
    import cv2

    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float64)
    pc = cam.ego_to_cam(corners)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    pts = [pc[i] for i in range(8) if pc[i, 2] > z_near]
    for i, j in edges:
        zi, zj = pc[i, 2], pc[j, 2]
        if (zi > z_near) != (zj > z_near):
            t = (z_near - zi) / (zj - zi)
            pts.append(pc[i] + t * (pc[j] - pc[i]))
    if len(pts) < 3:
        return None
    p = np.array(pts)
    cx, cy = cam.principal
    uv = np.stack([cam.fx * p[:, 0] / p[:, 2] + cx, cam.fy * p[:, 1] / p[:, 2] + cy], axis=1)
    uv = np.clip(uv, -4.0 * cam.width, 5.0 * cam.width)
    hull = cv2.convexHull(uv.astype(np.float32))
    return hull.reshape(-1, 2)


def ego_car_polygons(cam: CameraModel, car: EgoCarBox | None = None) -> list[np.ndarray]:
    """Ego car polygons in the image (one for the body, one for the cabin, float32 pixels); invisible parts omitted."""
    car = car or EgoCarBox()
    if not car.enabled:
        return []
    hl, hw, m = car.length_m / 2.0, car.width_m / 2.0, car.margin_m
    cx = car.center_x_m
    out = []
    body = project_box_polygon(cam, cx - hl - m, cx + hl + m, -hw - m, hw + m, 0.0, car.hood_height_m + m)
    cabin = project_box_polygon(
        cam, cx + car.cabin_rear_m - m, cx + car.cabin_front_m + m, -hw - m, hw + m, 0.0, car.height_m + m
    )
    for poly in (body, cabin):
        if poly is not None:
            out.append(poly)
    return out


def ego_car_polygon(cam: CameraModel, car: EgoCarBox | None = None) -> np.ndarray | None:
    """Convex hull of the ego car outline (pixels, float32); None when the ego car isn't visible. For masks use ego_car_polygons (tighter fit)."""
    import cv2

    polys = ego_car_polygons(cam, car)
    if not polys:
        return None
    return cv2.convexHull(np.concatenate(polys).astype(np.float32)).reshape(-1, 2)


def polygon_mask(height: int, width: int, polygons: list[np.ndarray], value: int = 255) -> np.ndarray:
    """Several polygons (pixel coordinates) -> uint8 mask."""
    import cv2

    m = np.zeros((height, width), np.uint8)
    for poly in polygons:
        if poly is None or len(poly) < 3:
            continue
        cv2.fillPoly(m, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], value)
    return m


def rect_norm_to_px(rect: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """Normalized rectangle (x0, y0, x1, y1) -> pixels (x0, y0, x1, y1), clipped to the picture and at least 1 pixel."""
    x0 = int(round(min(rect[0], rect[2]) * width))
    x1 = int(round(max(rect[0], rect[2]) * width))
    y0 = int(round(min(rect[1], rect[3]) * height))
    y1 = int(round(max(rect[1], rect[3]) * height))
    x0, x1 = max(0, min(width - 1, x0)), max(1, min(width, x1))
    y0, y1 = max(0, min(height - 1, y0)), max(1, min(height, y1))
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def exclusion_mask(
    cam: CameraModel,
    car: EgoCarBox | None = None,
    hud_rects_norm: list[tuple[float, float, float, float]] | None = None,
    extra_polys_norm: list[list[tuple[float, float]]] | None = None,
) -> np.ndarray:
    """Valid-pixel mask (255 = usable): excludes the ego car, HUD rectangles and custom polygons."""
    h, w = cam.height, cam.width
    bad: list[np.ndarray] = []
    if car is not None:
        bad.extend(ego_car_polygons(cam, car))
    for r in hud_rects_norm or []:
        x0, y0, x1, y1 = rect_norm_to_px(r, w, h)
        bad.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
    for p in extra_polys_norm or []:
        a = np.asarray(p, np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
        bad.append(a)
    return 255 - polygon_mask(h, w, bad)
