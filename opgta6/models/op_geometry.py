"""Camera geometry and image preprocessing for the openpilot driving model.

Coordinate frames (all right-handed)
------------------------------------
- openpilot device / calib: x forward, y right, z down; model outputs are in calib coordinates, origin at the camera.
- openpilot view: x right, y down, z forward (pinhole camera coordinates).
- This project's ego: x forward, y left, z up (docs/ARCHITECTURE.md), origin on "the road directly below the camera";
  the road is CameraModel.height_m meters below the camera: ego = (x, -y_calib, height_m - z_calib).

Calibration angles (roll / pitch / yaw, degrees) follow openpilot's rpyCalib (device_from_calib Euler angles):
- pitch > 0: camera looks down; the road vanishing point (horizon) is "above" the image center; same as "pitch" (down) in ARCHITECTURE.
- yaw   > 0: camera turned left; the road vanishing point is "right" of the image center.
- roll  > 0: camera rotated counterclockwise (seen from behind the camera); horizontal lines in the image dip to the right.

Preprocessing
-------------
openpilot's modeld hands NV12 frames to the warp compiled by tinygrad (examples/openpilot/compile_warp.py):
nearest-neighbor sampling (round half to even), out-of-range coordinates clamped to the border (edge pixels repeated), Y 512x256, U/V 256x128,
then packed into 6 channels [Y00, Y10, Y01, Y11, U, V] (128x256). The two views (narrow = medmodel,
wide = sbigmodel) are warped once each and stacked into new_img (2, 6, 128, 256) uint8. Cars without a wide camera
(and the openpilot simulator's single-camera mode) crop both views from the same frame with the same intrinsics; so does this code.

FramePacker precomputes each view's sample positions as integer indices, so each frame is a single numpy gather;
the result is bit-identical to op_vendor/warp.py (the line-by-line ported reference implementation) (see tests/test_openpilot_preprocess.py).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .op_vendor.transformations.camera import (
    get_calib_from_vp,
    view_frame_from_device_frame,
)
from .op_vendor.transformations.model import (
    MEDMODEL_INPUT_SIZE,
    get_warp_matrix,
)
from .op_vendor.transformations.orientation import rot_from_euler

MODEL_W, MODEL_H = MEDMODEL_INPUT_SIZE  # 512, 256 (narrow and wide views are the same size)
HEIGHT_INIT_M = 1.22  # openpilot calibrationd's default camera height

# YUV layouts within one frame
LAYOUT_NV12 = "nv12"  # Y plane + interleaved UV (openpilot camerad / Remote Play decoder)
LAYOUT_I420 = "i420"  # three planes Y + U + V (cv2.COLOR_BGR2YUV_I420)


@dataclass(frozen=True)
class CameraModel:
    """Pinhole model and mounting angles of the source camera (game picture or dashcam)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float = HEIGHT_INIT_M  # camera height above ground: used for drawing the path and ego z
    roll_deg: float = 0.0
    pitch_deg: float = 0.0  # +: looking down (horizon above image center)
    yaw_deg: float = 0.0  # +: turned left (vanishing point right of image center)
    name: str = ""

    # ---------- construction ----------
    @classmethod
    def from_hfov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        *,
        height_m: float = HEIGHT_INIT_M,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        name: str = "",
    ) -> "CameraModel":
        """Square pixels, principal point at the image center (same as openpilot CameraConfig: cx = w/2, cy = h/2)."""
        if not 1.0 < hfov_deg < 179.0:
            raise ValueError(f"unreasonable hfov_deg: {hfov_deg}")
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width, height, f, f, width / 2.0, height / 2.0, height_m, roll_deg, pitch_deg, yaw_deg, name)

    @classmethod
    def from_intrinsics(
        cls,
        width: int,
        height: int,
        fx: float,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
        **extrinsics: Any,
    ) -> "CameraModel":
        return cls(
            width, height, float(fx), float(fy if fy is not None else fx),
            float(cx if cx is not None else width / 2.0), float(cy if cy is not None else height / 2.0),
            **extrinsics,
        )

    @classmethod
    def comma_ar0231(cls, wide: bool = False, **extrinsics: Any) -> "CameraModel":
        """comma 3/3X road camera (AR0231/OX03C10, 1928x1208; f 2648, wide 567)."""
        f = 567.0 if wide else 2648.0
        return cls.from_intrinsics(1928, 1208, f, name="comma-ar0231" + ("-wide" if wide else ""), **extrinsics)

    @classmethod
    def comma_os04c10(cls, wide: bool = False, **extrinsics: Any) -> "CameraModel":
        """comma four (mici) OS04C10 road camera (1344x760; f 1141.5, wide 425.25)."""
        f = 567.0 / 4 * 3 if wide else 1522.0 * 3 / 4
        return cls.from_intrinsics(1344, 760, f, name="comma-os04c10" + ("-wide" if wide else ""), **extrinsics)

    @classmethod
    def gta_chase(cls, width: int = 1280, height: int = 720, **kw: Any) -> "CameraModel":
        """Simulator chase camera defaults (ARCHITECTURE.md: 2.2 m above ground, 8 deg pitch down, 70 deg HFOV; the 6 m behind the car is not handled here)."""
        kw = {"height_m": 2.2, "pitch_deg": 8.0, "name": "gta-chase"} | kw
        return cls.from_hfov(width, height, 70.0, **kw)

    @classmethod
    def gta_hood(cls, width: int = 1280, height: int = 720, **kw: Any) -> "CameraModel":
        """Simulator hood camera defaults (1.2 m above ground, 0 deg pitch, 60 deg HFOV)."""
        kw = {"height_m": 1.2, "pitch_deg": 0.0, "name": "gta-hood"} | kw
        return cls.from_hfov(width, height, 60.0, **kw)

    # ---------- properties ----------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def rpy_rad(self) -> np.ndarray:
        """openpilot rpyCalib (device_from_calib Euler angles, rad)."""
        return np.radians([self.roll_deg, self.pitch_deg, self.yaw_deg])

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / 2.0 / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.height / 2.0 / self.fy))

    def replace(self, **changes: Any) -> "CameraModel":
        return dataclasses.replace(self, **changes)

    def scaled(self, width: int, height: int) -> "CameraModel":
        """The same camera scaled to another resolution (field of view unchanged)."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return dataclasses.replace(
            self, width=width, height=height, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy
        )

    def with_vanishing_point(self, u: float, v: float) -> "CameraModel":
        """Set pitch / yaw from the road vanishing point (u, v) on screen, in pixels (openpilot get_calib_from_vp; roll unchanged)."""
        _, pitch, yaw = get_calib_from_vp(np.array([u, v], dtype=np.float64), self.K)
        return dataclasses.replace(self, pitch_deg=math.degrees(pitch), yaw_deg=math.degrees(yaw))

    def vanishing_point(self) -> tuple[float, float]:
        """Where straight ahead in calib (the road direction) projects on screen (pixels)."""
        uv = project_calib(self, np.array([[1e4, 0.0, 0.0]]))[0]
        return float(uv[0]), float(uv[1])

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["hfov_deg"] = round(self.hfov_deg, 4)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraModel":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------
# warp matrices and projection
# ---------------------------------------------------------------------------
def model_warp_matrices(cam: CameraModel) -> np.ndarray:
    """(2, 3, 3) float32: model pixels -> source pixels. [0] narrow (medmodel), [1] wide (sbigmodel).

    Same as modeld's single-camera mode: both views use the same source intrinsics cam.K and the same rpyCalib.
    """
    rpy = cam.rpy_rad
    K = cam.K
    return np.stack(
        [get_warp_matrix(rpy, K, False), get_warp_matrix(rpy, K, True)]
    ).astype(np.float32)


def calib_to_ego(points_calib: np.ndarray, height_m: float) -> np.ndarray:
    """openpilot calib (x forward, y right, z down, origin at the camera) -> project ego (x forward, y left, z up, origin on the road)."""
    p = np.asarray(points_calib, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = p[..., 0]
    out[..., 1] = -p[..., 1]
    out[..., 2] = height_m - p[..., 2]
    return out


def ego_to_calib(points_ego: np.ndarray, height_m: float) -> np.ndarray:
    p = np.asarray(points_ego, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = p[..., 0]
    out[..., 1] = -p[..., 1]
    out[..., 2] = height_m - p[..., 2]
    return out


def project_calib(cam: CameraModel, points_calib: np.ndarray, min_depth: float = 0.1) -> np.ndarray:
    """calib points (..., 3) -> source image pixels (..., 2); points behind the camera (depth < min_depth) return NaN.

    Same as the openpilot UI (augmented_road_view.py): K @ view_from_device @ device_from_calib.
    """
    p = np.asarray(points_calib, dtype=np.float64)
    shape = p.shape[:-1]
    p = p.reshape(-1, 3)
    view_from_calib = view_frame_from_device_frame @ rot_from_euler(cam.rpy_rad)
    pv = p @ view_from_calib.T  # view coordinates: z is depth
    uvw = pv @ cam.K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    uv[~(pv[:, 2] >= min_depth)] = np.nan
    return uv.reshape(*shape, 2)


def project_ego(cam: CameraModel, points_ego: np.ndarray, min_depth: float = 0.1) -> np.ndarray:
    """Project ego points (..., 3) -> source image pixels (..., 2)."""
    return project_calib(cam, ego_to_calib(points_ego, cam.height_m), min_depth)


def horizon_line(cam: CameraModel, half_width_rad: float = 0.6, n: int = 9) -> np.ndarray:
    """Points (n, 2) of the calib horizon (road plane at infinity) on the source image."""
    s = np.tan(np.linspace(-half_width_rad, half_width_rad, n))
    pts = np.stack([np.full(n, 1e5), s * 1e5, np.zeros(n)], axis=1)
    return project_calib(cam, pts)


def model_view_outline(cam: CameraModel, view: int, n_per_edge: int = 8) -> np.ndarray:
    """Outline (4*n, 2) of a model view (0 = narrow, 1 = wide) on the source image, for tuning FOV / pitch."""
    M = model_warp_matrices(cam)[view].astype(np.float64)
    w, h = MODEL_W - 1, MODEL_H - 1
    t = np.linspace(0, 1, n_per_edge, endpoint=False)
    edges = [
        np.stack([t * w, np.zeros_like(t)], 1),
        np.stack([np.full_like(t, w), t * h], 1),
        np.stack([(1 - t) * w, np.full_like(t, h)], 1),
        np.stack([np.zeros_like(t), (1 - t) * h], 1),
    ]
    pts = np.concatenate(edges)
    uvw = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ M.T
    return uvw[:, :2] / uvw[:, 2:3]


@dataclass(frozen=True)
class VirtualHood:
    """Virtual hood camera: reproject the chase (third-person) camera picture with a "road plane" homography into a dashcam view
    mounted at the front of the car, virt_height_m above ground, before handing it to openpilot (which was trained on windshield views).

    The source camera (CameraModel: intrinsics, height above ground, pitch) is at body x = src_x_m (chase camera behind the car -> negative);
    the virtual camera is at x = virt_x_m, virt_height_m above ground, aligned with the body (rpy = 0, i.e. openpilot's calib frame).
    A model pixel's ray going down hits the road -> take that road point's position in the source camera; going up (above the horizon) -> treated as
    infinitely far, rotation only (the two are continuous at the horizon). Things on the road (lane lines, curbs, road surface) are geometrically correct;
    objects above the road (cars, trees) get stretched; the road within about 10 m ahead of the virtual camera is hidden by the ego car (its own roof in the source picture).
    """

    src_x_m: float
    virt_x_m: float = 0.5
    virt_height_m: float = HEIGHT_INIT_M


def virtual_hood_maps(src: CameraModel, vh: VirtualHood, w: int, h: int, uv: bool = False) -> np.ndarray:
    """(2, 2, H, W) float32: model pixels -> source pixels (sx, sy); [0] narrow (medmodel), [1] wide (sbigmodel).

    With uv=True it is the UV plane (model and source both half resolution), consistent with how FramePacker multiplies the 3x3 matrix by UV_SCALE:
    take the point for (2x, 2y) of the model Y plane and divide by 2. Points where projection fails (shouldn't happen in theory) get an off-screen coordinate.
    """
    from .op_vendor.transformations.model import calib_from_medmodel, calib_from_sbigmodel

    k = 2 if uv else 1
    W_m, H_m = MODEL_W // k, MODEL_H // k
    xs = np.arange(W_m, dtype=np.float64) * k
    ys = np.arange(H_m, dtype=np.float64) * k
    X, Y = np.meshgrid(xs, ys)
    pix = np.stack([X, Y, np.ones_like(X)], -1)  # (H, W, 3)
    out = np.empty((2, 2, H_m, W_m), np.float32)
    for v, cfm in enumerate((calib_from_medmodel, calib_from_sbigmodel)):
        ray = pix @ np.asarray(cfm, np.float64).T  # calib: x forward, y right, z down
        rz = ray[..., 2]
        ground = rz > 1e-9
        s_far = 1e4 / np.linalg.norm(ray, axis=-1)
        s = np.where(ground, vh.virt_height_m / np.where(ground, rz, 1.0), s_far)
        s = np.minimum(s, s_far)  # road points too close to the horizon are also treated as far away
        P = ray * s[..., None]  # relative to the virtual camera (calib)
        # -> ego coordinates with origin on "the road directly below the source camera" (x forward, y left, z up)
        ego = np.stack([P[..., 0] + vh.virt_x_m - vh.src_x_m, -P[..., 1], vh.virt_height_m - P[..., 2]], -1)
        uvs = project_ego(src, ego)
        sx = uvs[..., 0] * (w / src.width) / k
        sy = uvs[..., 1] * (h / src.height) / k
        out[v, 0] = np.nan_to_num(sx, nan=-1e6, posinf=-1e6, neginf=-1e6)
        out[v, 1] = np.nan_to_num(sy, nan=-1e6, posinf=-1e6, neginf=-1e6)
    return out


def _round_clip(sx: np.ndarray, sy: np.ndarray, w_src: int, h_src: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same rounding (round half to even) and clamping as nn_source_coords."""
    xr = np.round(sx.astype(np.float32))
    yr = np.round(sy.astype(np.float32))
    inb = (xr >= 0) & (xr <= w_src - 1) & (yr >= 0) & (yr <= h_src - 1)
    return xr.clip(0, w_src - 1).astype(np.intp), yr.clip(0, h_src - 1).astype(np.intp), inb


# ---------------------------------------------------------------------------
# frame -> new_img
# ---------------------------------------------------------------------------
def nn_source_coords(
    M: np.ndarray, w_dst: int, h_dst: int, w_src: int, h_src: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sampling coordinates of tinygrad warp_perspective_tinygrad: returns (xi, yi, in_bounds), shape (h_dst, w_dst).

    float32 math, round half to even, clamped to [0, w-1] x [0, h-1], same as op_vendor/warp.py.
    """
    M = np.asarray(M, dtype=np.float32)
    x = np.arange(w_dst, dtype=np.float32)[None, :]
    y = np.arange(h_dst, dtype=np.float32)[:, None]
    sx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    sy = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    sw = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = sx / sw
        sy = sy / sw
    xr = np.round(sx)
    yr = np.round(sy)
    xr = np.where(np.isfinite(xr), xr, 0)  # avoid NaN-to-int conversion with a degenerate homography (sw = 0)
    yr = np.where(np.isfinite(yr), yr, 0)
    inb = (xr >= 0) & (xr <= w_src - 1) & (yr >= 0) & (yr <= h_src - 1)
    xi = xr.clip(0, w_src - 1).astype(np.intp)
    yi = yr.clip(0, h_src - 1).astype(np.intp)
    return xi, yi, inb


UV_SCALE = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32)


class FramePacker:
    """Turn one source frame (NV12 or BGR) into the model input new_img (2, 6, 128, 256) uint8.

    Sample indices are cached per (layout, width, height); if the frame resolution differs from cam, assume the same camera scaled (field of view unchanged).
    """

    def __init__(self, cam: CameraModel, vhood: VirtualHood | None = None) -> None:
        self.cam = cam
        self.vhood = vhood  # if given -> use the virtual hood camera's per-pixel map instead of a 3x3 rotation homography
        self.M = model_warp_matrices(cam)  # in pixels of cam.width x cam.height
        self._cache: dict[tuple, np.ndarray] = {}
        self.coverage: tuple[float, float] = (1.0, 1.0)  # fraction of samples "inside the picture" for the last indices

    def warp_matrices_for(self, w: int, h: int) -> np.ndarray:
        """When the source resolution differs, convert M to w x h pixel coordinates."""
        if (w, h) == (self.cam.width, self.cam.height):
            return self.M
        S = np.diag([w / self.cam.width, h / self.cam.height, 1.0]).astype(np.float32)
        return np.einsum("ij,vjk->vik", S, self.M).astype(np.float32)

    def index_map(
        self, layout: str, w: int, h: int, stride: int | None = None, uv_offset: int | None = None
    ) -> np.ndarray:
        """(2, 6, 128, 256) indices into the frame's 1-D byte array."""
        stride = w if stride is None else stride
        key = (layout, w, h, stride, uv_offset)
        idx = self._cache.get(key)
        if idx is not None:
            return idx
        if w % 2 or h % 2:
            raise ValueError(f"YUV420 frame width and height must be even: {w}x{h}")
        Ms = self.warp_matrices_for(w, h)
        if self.vhood is not None:
            maps_y = virtual_hood_maps(self.cam, self.vhood, w, h)
            maps_uv = virtual_hood_maps(self.cam, self.vhood, w, h, uv=True)
        idx = np.empty((2, 6, MODEL_H // 2, MODEL_W // 2), dtype=np.intp)
        cover = []
        for v in range(2):
            if self.vhood is not None:
                xi, yi, inb = _round_clip(maps_y[v, 0], maps_y[v, 1], w, h)
            else:
                xi, yi, inb = nn_source_coords(Ms[v], MODEL_W, MODEL_H, w, h)
            iy = yi * stride + xi
            idx[v, 0] = iy[0::2, 0::2]
            idx[v, 1] = iy[1::2, 0::2]
            idx[v, 2] = iy[0::2, 1::2]
            idx[v, 3] = iy[1::2, 1::2]
            if self.vhood is not None:
                xu, yu, _ = _round_clip(maps_uv[v, 0], maps_uv[v, 1], w // 2, h // 2)
            else:
                xu, yu, _ = nn_source_coords(Ms[v] * UV_SCALE, MODEL_W // 2, MODEL_H // 2, w // 2, h // 2)
            if layout == LAYOUT_NV12:
                base = stride * h if uv_offset is None else uv_offset
                iu = base + yu * stride + 2 * xu
                idx[v, 4] = iu
                idx[v, 5] = iu + 1
            elif layout == LAYOUT_I420:
                if stride != w or uv_offset is not None:
                    raise ValueError("I420 layout does not support stride / uv_offset")
                iu = w * h + yu * (w // 2) + xu
                idx[v, 4] = iu
                idx[v, 5] = iu + (w // 2) * (h // 2)
            else:
                raise ValueError(f"unknown layout {layout}")
            cover.append(float(inb.mean()))
        self.coverage = (cover[0], cover[1])
        self._cache[key] = idx
        return idx

    # ---------- public ----------
    def pack_flat(self, flat: np.ndarray, layout: str, w: int, h: int, **kw: Any) -> np.ndarray:
        return flat[self.index_map(layout, w, h, **kw)]

    def pack_nv12(self, nv12: np.ndarray, w: int | None = None, h: int | None = None) -> np.ndarray:
        """nv12: uint8 of shape (h*3//2, w) (opgta6 Frame NV12 layout)."""
        if w is None or h is None:
            h = nv12.shape[0] * 2 // 3
            w = nv12.shape[1]
        flat = np.ascontiguousarray(nv12).reshape(-1)
        return self.pack_flat(flat, LAYOUT_NV12, w, h)

    def pack_bgr(self, bgr: np.ndarray) -> np.ndarray:
        """BGR -> BT.601 limited range I420 (same YUV coefficients as the comma device ISP) -> new_img."""
        import cv2

        h, w = bgr.shape[:2]
        if w % 2 or h % 2:
            bgr = bgr[: h // 2 * 2, : w // 2 * 2]
            h, w = bgr.shape[:2]
        i420 = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2YUV_I420)
        return self.pack_flat(i420.reshape(-1), LAYOUT_I420, w, h)

    def pack(self, frame: Any) -> np.ndarray:
        """Accepts an opgta6.types.Frame (NV12 or BGR24) or a BGR ndarray."""
        from ..protocol import FMT_BGR24, FMT_NV12

        if isinstance(frame, np.ndarray):
            return self.pack_bgr(frame)
        if frame.fmt == FMT_NV12:
            return self.pack_nv12(frame.data, frame.width, frame.height)
        if frame.fmt == FMT_BGR24:
            return self.pack_bgr(frame.data)
        raise ValueError(f"unsupported frame format {frame.fmt}")
