"""rpbridge 1920×1080 NV12 → openpilot's (PC posing as tici) aligned 1928×1208 NV12.

No scaling, centred with padding (4 px left and right, 64 rows top and bottom): together with the openpilot patch
OPGTA6_PC_FOCAL=1371 (focal length for a 70° horizontal FOV), modeld's warp is computed at runtime from the intrinsics and
rpyCalib, so the picture never needs resampling.
Optionally masks the roof band: in the chase camera our own car sits exactly where the model expects a "close lead car"
(see report: ego-car issue).
Pure numpy, no openpilot dependency; unit tests call it directly.
"""

from __future__ import annotations

from collections import deque

import numpy as np

OP_W, OP_H = 1928, 1208


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def nv12_info(w: int, h: int) -> tuple[int, int, int, int]:
    """Same as openpilot system/camerad/cameras/nv12_info.get_nv12_info: (stride, y_height, uv_height, size)."""
    stride = _align(w, 128)
    y_height = _align(h, 32)
    uv_height = _align(h // 2, 16)
    y_plane = stride * y_height
    uv_plane = stride * uv_height + 4096
    size = y_plane + uv_plane + max(16 * 1024, 8 * stride)
    size = _align(size, 4096)
    size += _align(w, 512) * 512
    size = _align(size, 4096)
    return stride, y_height, uv_height, size


class FramePacker:
    """Place source NV12 (shape (h*3/2, w)) into openpilot's aligned buffer and return bytes.

    mask: normalized rectangle (x0, y0, x1, y1) on the source frame; None =
    no mask. Masked area: Y filled with mask_y, UV with 128 (neutral grey).
    """

    def __init__(self, src_w: int = 1920, src_h: int = 1080, dst_w: int = OP_W, dst_h: int = OP_H,
                 mask: tuple[float, float, float, float] | None = None, mask_y: int = 110) -> None:
        if src_w > dst_w or src_h > dst_h:
            raise ValueError(f"source {src_w}x{src_h} is larger than the {dst_w}x{dst_h} target")
        self.src_w, self.src_h, self.dst_w, self.dst_h = src_w, src_h, dst_w, dst_h
        self.stride, self.y_height, self.uv_height, self.size = nv12_info(dst_w, dst_h)
        self.ox = (dst_w - src_w) // 2 // 2 * 2  # UV is interleaved: the horizontal offset must be even
        self.oy = (dst_h - src_h) // 2 // 2 * 2
        self.buf = np.zeros(self.size, np.uint8)
        self.y = self.buf[: self.stride * self.y_height].reshape(self.y_height, self.stride)
        uv0 = self.stride * self.y_height
        self.uv = self.buf[uv0: uv0 + self.stride * self.uv_height].reshape(self.uv_height, self.stride)
        self.y[:] = 16  # padding = black (limited range)
        self.uv[:] = 128
        self.mask_y = int(mask_y)
        self.mask_px: tuple[int, int, int, int] | None = None
        self.set_mask(mask)

    def set_mask(self, mask: tuple[float, float, float, float] | None) -> None:
        if mask is None:
            self.mask_px = None
            return
        x0, y0, x1, y1 = mask
        px = (int(round(x0 * self.src_w)) // 2 * 2, int(round(y0 * self.src_h)) // 2 * 2,
              int(round(x1 * self.src_w)) // 2 * 2, int(round(y1 * self.src_h)) // 2 * 2)
        self.mask_px = (max(0, px[0]), max(0, px[1]), min(self.src_w, px[2]), min(self.src_h, px[3]))

    def pack(self, nv12: np.ndarray) -> bytes:
        h, w = self.src_h, self.src_w
        if nv12.shape != (h * 3 // 2, w):
            raise ValueError(f"NV12 shape {nv12.shape} is not {(h * 3 // 2, w)}")
        oy, ox = self.oy, self.ox
        self.y[oy: oy + h, ox: ox + w] = nv12[:h]
        self.uv[oy // 2: oy // 2 + h // 2, ox: ox + w] = nv12[h:]
        if self.mask_px is not None:
            x0, y0, x1, y1 = self.mask_px
            self.y[oy + y0: oy + y1, ox + x0: ox + x1] = self.mask_y
            self.uv[(oy + y0) // 2: (oy + y1) // 2, ox + x0: ox + x1] = 128
        return self.buf.tobytes()

    def src_to_dst(self, x: float, y: float) -> tuple[float, float]:
        """Source pixel coordinates → openpilot buffer pixel coordinates (for checking the horizon position)."""
        return x + self.ox, y + self.oy


# ------------------------------------------------------------------
# virtual camera (chase camera → camera at the windshield position)
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402


@dataclass(frozen=True)
class ChaseCam:
    """The game's chase camera (source): x_m = fore/aft position relative to the body
    centre (negative = behind), height above ground, pitch (down positive), horizontal FOV."""

    hfov_deg: float = 70.0
    height_m: float = 3.1
    pitch_deg: float = 9.3
    x_m: float = -9.6
    width: int = 1920
    height: int = 1080

    @property
    def focal(self) -> float:
        return 0.5 * self.width / math.tan(math.radians(self.hfov_deg) / 2)


@dataclass(frozen=True)
class VCamSpec:
    """Virtual camera: x_m = relative to the body centre (forward positive;
    windshield ≈ +1), height above ground, pitch (= openpilot's rpyCalib pitch).

    y_m = sideways position relative to the car's centre line (left positive), like a device mounted off-centre.
    2026-12-25 census (88 drives D178-D342, 33,878 straight steady samples): openpilot keeps the camera 0.17 m LEFT of its
    own lane-line middle (median; at every lane width, speed and lane position, and while asking for ~0 curvature, so it is
    openpilot's chosen path, not a steering error; pictures: 0.09 m left). Moving the virtual camera left by y_m moves the
    car that much to the right of where openpilot puts the camera. Lane lines in modelV2 are then relative to the virtual
    camera: the car sits y_m to the RIGHT of what they say."""

    x_m: float = 1.0
    height_m: float = 2.2
    pitch_deg: float = 0.0
    y_m: float = 0.0


def _cam_axes(pitch: float) -> np.ndarray:
    """Camera axes (rows = right, down, forward) expressed in road
    coordinates (x forward, y left, z up); pitch down positive."""
    s, c = math.sin(pitch), math.cos(pitch)
    return np.array([[0.0, -1.0, 0.0], [-s, 0.0, -c], [c, 0.0, -s]])


class VirtualCamera:
    """Reproject the chase-camera picture into a pinhole camera "on the
    car" via a ground homography, output openpilot's 1928×1208 NV12 buffer.

    Below the horizon: the ray's ground hit point (z = 0) is projected back into the chase camera and sampled → lane lines
    and other road markings have exactly the right geometry;
    above the horizon: rotation only (points at infinity, translation irrelevant) → sky and distant scenery are correct. The
    two are continuous at the horizon.
    Objects above the road (lead cars etc.) have parallax: with the camera height unchanged they are only stretched
    upwards a little (≈ 0.4° at 30 m).
    Road covered by our own body in the chase camera, and road outside the source frame, is filled with neutral grey
    (fill_y) and then filled in by temporal hole filling.
    Our own body: by default ray occlusion uses 3D boxes (EGO_BOXES); when set_ego_rect() gives an "ego box on the source
    frame" (measured by YOLO, different for each car) that is used instead — no guessing the vehicle model, and a tall
    vehicle's roof is not projected as an obstacle on the road ahead.
    Virtual camera focal length = source focal length, principal point at the centre (= openpilot pc intrinsics, so
    OPGTA6_PC_FOCAL needs no change).
    """

    # Ego car (relative to the body centre, metres): boxes of (x0, x1, half-width,
    # height) — cabin to windshield, bonnet to front bumper; conservative (pickups, SUVs)
    EGO_BOXES = ((-2.7, 0.6, 1.15, 1.95), (0.6, 2.8, 1.15, 1.25))

    def __init__(self, src: ChaseCam, vc: VCamSpec, dst_w: int = OP_W, dst_h: int = OP_H,
                 ego_boxes: tuple[tuple[float, float, float, float], ...] | None = None, fill_y: int = 70,
                 temporal: bool = True, ego_rect: tuple[float, float, float, float] | None = None,
                 dst_focal: float | None = None, boxes_h: float | None = None) -> None:

        self.src, self.vc = src, vc
        # chase camera height the 3D ego boxes were made for: with another one they grow or shrink with it, so that they hide the
        # same part of the picture (2026-12-28: a pickup's farther camera made them smaller and its roof was taken for a car ahead)
        self.boxes_h = float(boxes_h) if boxes_h else src.height_m
        self.dst_w, self.dst_h = dst_w, dst_h
        # default focal length = source focal length (= openpilot pc intrinsics).
        # dst_focal: FOV wanted by another model (e.g. a 120° wide front camera)
        self.f = float(dst_focal) if dst_focal else src.focal
        self.fill_y = int(fill_y)
        self.stride, self.y_height, self.uv_height, self.size = nv12_info(dst_w, dst_h)
        self.buf = np.zeros(self.size, np.uint8)
        self.y = self.buf[: self.stride * self.y_height].reshape(self.y_height, self.stride)
        uv0 = self.stride * self.y_height
        self.uv = self.buf[uv0: uv0 + self.stride * self.uv_height].reshape(self.uv_height, self.stride)
        self.y[:] = 16
        self.uv[:] = 128
        self.ego_boxes = tuple(ego_boxes or self.EGO_BOXES)
        # model input region (3° above to 12.9° below the horizon, ±25° left/right):
        # fill_frac_model = fraction of it filled with grey (0 = our own car not visible)
        self._model_rows = slice(int(0.5 * dst_h - self.f * math.tan(math.radians(3.0 - vc.pitch_deg))),
                                 int(0.5 * dst_h + self.f * math.tan(math.radians(12.9 + vc.pitch_deg))))
        half = int(self.f * math.tan(math.radians(25.0)))
        self._model_cols = slice(dst_w // 2 - half, dst_w // 2 + half)
        # openpilot's two model inputs (common/transformations/model.py): main view 512×256, focal 910 (±15.7°, 3.0° up,
        # 12.9° down); wide view 512×256, focal 455 (±29.4°, 18.5° up, 12.9° down). Without a wide camera modeld crops both
        # from this virtual camera frame
        self.auto_exposure: float | None = None  # target road brightness (Y); None = no adjustment (_expose)
        self.exp_gamma: float | None = None
        self.model_crops = {name: self._crop(fl, cy) for name, fl, cy in
                            (("narrow", 910.0, 47.6), ("wide", 455.0, 0.5 * (256 + 47.6)))}
        self._pending = None  # tables rebuilt in the background (new pitch, new ego box), swapped in on the next pack
        self._building = False
        rect = None if ego_rect is None else tuple(float(x) for x in ego_rect)
        self._want = (src, rect)  # latest requested geometry (including one still being rebuilt / not yet swapped in)
        self._install(self._build_maps(src, rect))
        # temporal hole filling: road hidden by our own body is filled from the
        # previous composite frame, warped by ego motion (ground homography)
        self.temporal = temporal
        K = np.array([[self.f, 0.0, 0.5 * dst_w], [0.0, self.f, 0.5 * dst_h], [0.0, 0.0, 1.0]])
        self.G = K @ _cam_axes(math.radians(vc.pitch_deg)) @ np.diag([1.0, 1.0, -vc.height_m])  # ground (x, y, 1) → pixel
        self.G_inv = np.linalg.inv(self.G)
        self.comp_y: np.ndarray | None = None
        self.comp_uv: np.ndarray | None = None
        # Fill fading: when stopped (or very slow) the filled area gets no new information → each frame fade it by `fade`
        # towards the colour of the road just beyond its top edge.
        # 2026-11-20 night intersection: after the lead drove off, its ghost (pushed into the fill as if it were ground)
        # stayed → the model saw a lead at 4.7 m and wouldn't go.
        # 0.05 per frame (20 Hz) → 36% left after 1 s, 5% after 3 s; no fading above fade_dx metres per frame (0.15 = 3 m/s)
        # (what is pushed in is real road)
        self.fade, self.fade_dx = 0.05, 0.15

    # road coordinates → source pixels
    def _project_src(self, src: ChaseCam, X, Y, Z, direction: bool = False):
        R = _cam_axes(math.radians(src.pitch_deg))
        if not direction:
            Z = Z - src.height_m
        qx = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z
        qy = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z
        qz = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z
        with np.errstate(divide="ignore", invalid="ignore"):
            u = src.focal * qx / qz + 0.5 * src.width
            v = src.focal * qy / qz + 0.5 * src.height
        return u, v, qz

    def _build_maps(self, src: ChaseCam, rect: tuple[float, float, float, float] | None) -> dict:
        """Compute remap tables, fill mask and ROI from the source camera geometry and ego
        occlusion (≈ 0.1–0.2 s; reads parameters only, can run in a background thread)."""
        import cv2

        dst_w, dst_h = self.dst_w, self.dst_h
        mx, my, gfill_y = self._map(src, rect, np.arange(dst_w) + 0.0, np.arange(dst_h) + 0.0)
        ux, uy, gfill_uv = self._map(src, rect, 2.0 * np.arange(dst_w // 2) + 0.5, 2.0 * np.arange(dst_h // 2) + 0.5)
        valid = ux > -50
        ux = np.where(valid, (ux - 0.5) / 2.0, -100.0).astype(np.float32)
        uy = np.where(valid, (uy - 0.5) / 2.0, -100.0).astype(np.float32)
        rows = np.nonzero(gfill_y.any(axis=1))[0]
        cols = np.nonzero(gfill_y.any(axis=0))[0]
        roi = (int(cols.min()) // 2 * 2, int(rows.min()) // 2 * 2, min(dst_w, int(cols.max()) // 2 * 2 + 2),
               min(dst_h, int(rows.max()) // 2 * 2 + 2)) if len(rows) else None
        band = None  # a visible strip of road just beyond the fill's top edge (target colour for fill fading)
        if len(rows):
            top = int(rows.min())
            tc = np.nonzero(gfill_y[top])[0]
            r0, r1 = max(0, top - 24), max(1, top - 4)
            if len(tc) and r1 > r0:
                band = (r0 // 2 * 2, r1 // 2 * 2, int(tc.min()) // 2 * 2, int(tc.max()) // 2 * 2 + 2)
        return {"src": src, "rect": rect, "map_y": cv2.convertMaps(mx, my, cv2.CV_16SC2),
                "map_uv": cv2.convertMaps(ux, uy, cv2.CV_16SC2), "gfill_y": gfill_y, "gfill_uv": gfill_uv, "roi": roi,
                "band": band, "fill_frac_model": float(np.mean(mx[self._model_rows, self._model_cols] < -50))}

    def _install(self, m: dict) -> None:
        self.src, self.ego_rect = m["src"], m["rect"]
        self.map_y, self.map_uv = m["map_y"], m["map_uv"]
        self.gfill_y, self.gfill_uv, self.roi = m["gfill_y"], m["gfill_uv"], m["roi"]
        self.band = m.get("band")
        self.fill_frac_model = m["fill_frac_model"]

    @property
    def T(self) -> float:
        """How many metres the virtual camera is ahead of the source camera."""
        return self.vc.x_m - self.src.x_m

    @property
    def ego_rect_wanted(self) -> tuple[float, float, float, float] | None:
        """Latest requested ego box (including one being rebuilt in the background)."""
        return self._want[1]

    @property
    def src_pitch_deg(self) -> float:
        """Latest requested chase-camera pitch (including one being rebuilt
        in the background, so the calibration loop doesn't correct twice)."""
        return self._want[0].pitch_deg

    def _rebuild(self, src: ChaseCam, rect: tuple[float, float, float, float] | None, background: bool) -> bool:
        import threading

        if self._building:
            return False  # previous rebuild still running: the caller tries again later
        self._want = (src, rect)
        if not background:
            self._install(self._build_maps(src, rect))
            return True
        self._building = True

        def work() -> None:
            try:
                self._pending = self._build_maps(src, rect)
            finally:
                self._building = False

        threading.Thread(target=work, daemon=True).start()
        return True

    def set_src_pitch(self, pitch_deg: float, background: bool = True) -> bool:
        """Change the chase-camera pitch (for online calibration): rebuild tables in the background
        and swap them in on the next pack. Ignored while a rebuild is running; returns False."""
        import dataclasses

        src, rect = self._want
        return self._rebuild(dataclasses.replace(src, pitch_deg=float(pitch_deg)), rect, background)

    def set_src_geometry(self, height_m: float, x_m: float, background: bool = True) -> bool:
        """Another vehicle: its chase camera is higher or lower, and farther back or closer (opbridge/camheight.py)."""
        import dataclasses

        src, rect = self._want
        return self._rebuild(dataclasses.replace(src, height_m=float(height_m), x_m=float(x_m)), rect, background)

    def set_ego_rect(self, rect: tuple[float, float, float, float] | None, background: bool = True) -> bool:
        """Ego box on the source frame (normalized x0, y0, x1, y1; None = back
        to the 3D boxes): road inside the box is treated as hidden by the body."""
        src, _ = self._want
        return self._rebuild(src, None if rect is None else tuple(float(x) for x in rect), background)

    def _occluded(self, src: ChaseCam, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Whether the source camera's ray to ground point (X, Y)
        (relative to the source camera) passes through the ego boxes."""
        h = src.height_m
        occ = np.zeros(X.shape, bool)
        xc = -src.x_m
        with np.errstate(divide="ignore", invalid="ignore"):
            for bx0, bx1, hw, H in np.array(self.ego_boxes, float) * (h / self.boxes_h):
                x0, x1 = xc + bx0, xc + bx1
                lo = np.maximum(x0, X * (1.0 - H / h))  # where the ray drops below the box top
                hi = np.minimum(np.minimum(x1, X), np.where(np.abs(Y) > 1e-9, hw * X / np.abs(Y), np.inf))
                occ |= (X > 0) & (lo < hi)
        return occ

    def _crop(self, fl: float, cy: float, w: int = 512, h: int = 256) -> tuple[slice, slice]:
        """Region of a model input (w×h, focal fl, principal row cy) on
        this virtual camera frame (approximation for pitch vc.pitch_deg)."""
        up, down = math.atan(cy / fl), math.atan((h - cy) / fl)
        p = math.radians(self.vc.pitch_deg)
        half = int(self.f * (0.5 * w) / fl)
        rows = slice(int(0.5 * self.dst_h - self.f * math.tan(up - p)), int(0.5 * self.dst_h + self.f * math.tan(down + p)))
        return rows, slice(self.dst_w // 2 - half, self.dst_w // 2 + half)

    def _map(self, src: ChaseCam, rect: tuple[float, float, float, float] | None, us: np.ndarray,
             vs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        uu, vv = np.meshgrid(us, vs)
        cx, cy = 0.5 * self.dst_w, 0.5 * self.dst_h
        a = (uu - cx) / self.f
        b = (vv - cy) / self.f
        R = _cam_axes(math.radians(self.vc.pitch_deg))
        dX = a * R[0, 0] + b * R[1, 0] + R[2, 0]
        dY = a * R[0, 1] + b * R[1, 1] + R[2, 1]
        dZ = a * R[0, 2] + b * R[1, 2] + R[2, 2]
        ground = dZ < -1e-3 * np.sqrt(dX * dX + dY * dY)  # ground within 3 km
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(ground, -self.vc.height_m / dZ, 0.0)
        # ground point relative to the chase camera (which sits on the car's centre line): the virtual camera is vc.y_m to the left
        gY = self.vc.y_m + s * dY
        T = self.vc.x_m - src.x_m  # of the tables being built, not of those in use
        gu, gv, gq = self._project_src(src, T + s * dX, gY, np.zeros_like(s))
        su, sv, sq = self._project_src(src, dX, dY, dZ, direction=True)
        u = np.where(ground, gu, su)
        v = np.where(ground, gv, sv)
        ok = np.where(ground, gq > 0.1, sq > 1e-6)
        w, h = src.width, src.height
        if rect is None:
            on_ego = ground & self._occluded(src, T + s * dX, gY)
        else:
            x0, y0, x1, y1 = rect
            on_ego = ground & (gu >= x0 * w) & (gu <= x1 * w) & (gv >= y0 * h) & (gv <= y1 * h)
        out_src = ground & ((u < 0) | (u > w - 1) | (v < 0) | (v > h - 1))
        bad = ~ok | on_ego | out_src
        ground_fill = ground & ok & (on_ego | out_src)
        u = np.clip(u, 0, w - 1)  # sky beyond the source's top edge: use the top row (edge replication)
        v = np.clip(v, 0, h - 1)
        u = np.where(bad, -100.0, u).astype(np.float32)
        v = np.where(bad, -100.0, v).astype(np.float32)
        return u, v, ground_fill

    @property
    def ego_x_m(self) -> float:
        """x of the body centre in virtual camera coordinates (openpilot model frame): behind the camera → negative."""
        return -self.vc.x_m

    def reset_fill(self) -> None:
        """Drop the hole-filling history (e.g. camera facing backwards during
        an R3 reverse): the next frame is prefilled from the road ahead again."""
        self.comp_y = None
        self.comp_uv = None

    def motion_h(self, dx: float, dpsi: float) -> np.ndarray:
        """New frame pixel → previous frame pixel (ground point): the
        virtual camera moved forward dx metres and turned left dpsi radians."""
        c, sn = math.cos(dpsi), math.sin(dpsi)
        M = np.array([[c, -sn, dx * math.cos(0.5 * dpsi)], [sn, c, dx * math.sin(0.5 * dpsi)], [0.0, 0.0, 1.0]])
        return self.G @ M @ self.G_inv

    def yaw_h(self, yaw_deg: float) -> np.ndarray:
        """Output pixel → unrotated virtual camera pixel: the virtual camera turns right by
        yaw_deg (about its own vertical axis; pure rotation = homography, independent of depth)."""
        a = math.radians(yaw_deg)
        K = np.array([[self.f, 0.0, 0.5 * self.dst_w], [0.0, self.f, 0.5 * self.dst_h], [0.0, 0.0, 1.0]])
        R = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
        return K @ R @ np.linalg.inv(K)

    def pack(self, nv12: np.ndarray, motion: tuple[float, float] | None = None, yaw_deg: float = 0.0,
             billboards: list | None = None, ahead: tuple[float, float] | None = None) -> bytes:
        """motion = (metres forward, radians left): ego motion from the previous frame to this one, for temporal hole
        filling; None = treat as not moving.
        ahead = the same from this frame to the moment it is shown (PictureLead): the road is moved by it, the far scenery
        only turned; vehicles stay where they were seen (they drive too).
        yaw_deg = car heading relative to the chase camera (right positive; minimap arrow). In curves the camera lags the
        heading (median 4°, p90 8–17°); uncompensated, the "lane relative to heading" angle the model measured ≈ 1.05 × this
        angle (measured 2026-11-20, correlation 0.8) → it thought the car was misaligned and kept correcting.
        Before output the virtual camera is turned to the car's heading (temporal hole filling still works on the
        camera-direction picture).
        billboards = result of billboard_boxes(): vehicles drawn as
        upright planes (not written into the hole-filling history)."""
        import cv2

        if self._pending is not None:
            m, self._pending = self._pending, None
            self._install(m)
        h, w = self.src.height, self.src.width
        if nv12.shape != (h * 3 // 2, w):
            raise ValueError(f"NV12 shape {nv12.shape} is not {(h * 3 // 2, w)}")
        y = cv2.remap(nv12[:h], self.map_y[0], self.map_y[1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=self.fill_y)
        uv_src = nv12[h:].reshape(h // 2, w // 2, 2)
        uv = cv2.remap(uv_src, self.map_uv[0], self.map_uv[1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128))
        if self.temporal and self.roi is not None:
            if self.comp_y is None:
                # first frame, no history yet: fill by shifting the road ahead
                # backwards (a grey patch would be taken for a lead car)
                self._prefill(y, uv)
            if self.comp_y is not None:
                H = self.motion_h(*(motion or (0.0, 0.0)))
                x0, y0, x1, y1 = self.roi
                T = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
                wy = cv2.warpPerspective(self.comp_y, H @ T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=self.fill_y)
                m = self.gfill_y[y0:y1, x0:x1]
                y[y0:y1, x0:x1][m] = wy[m]
                S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
                ux0, uy0, ux1, uy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
                Tuv = np.array([[1.0, 0.0, ux0], [0.0, 1.0, uy0], [0.0, 0.0, 1.0]])
                wuv = cv2.warpPerspective(self.comp_uv, np.linalg.inv(S) @ H @ S @ Tuv, (ux1 - ux0, uy1 - uy0),
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=(128, 128))
                muv = self.gfill_uv[uy0:uy1, ux0:ux1]
                uv[uy0:uy1, ux0:ux1][muv] = wuv[muv]
                a = self.fade * max(0.0, 1.0 - abs((motion or (0.0, 0.0))[0]) / self.fade_dx)
                if a > 0 and self.band is not None:
                    self._fade_fill(y, uv, a)
            self.comp_y, self.comp_uv = y, uv
            y, uv = self._smooth_fill(y, uv, motion)
        turn = abs(yaw_deg) >= 0.2
        if turn or ahead is not None:
            y, uv = self._show(y, uv, yaw_deg if turn else 0.0, ahead)
        if billboards:
            # not written into the hole-filling history (upright planes pushed along as ground would smear)
            y, uv = y.copy(), uv.copy()
            self._render_billboards(y, uv, nv12, billboards, np.linalg.inv(self.yaw_h(yaw_deg)) if turn else None)
        if self.auto_exposure:
            y = self._expose(y)
        self.y[: self.dst_h, : self.dst_w] = y
        self.uv[: self.dst_h // 2, : self.dst_w] = uv.reshape(self.dst_h // 2, self.dst_w)
        return self.buf.tobytes()

    def _show(self, y: np.ndarray, uv: np.ndarray, yaw_deg: float, ahead: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
        """The picture seen from where the car is when it is shown, with the camera turned to the car's heading: the road
        (below the horizon) by the ground homography, everything above by the rotation only. One resampling for both."""
        import cv2

        R = self.yaw_h(yaw_deg)
        sky = ground = R
        if ahead is not None:
            sky = self.yaw_h(-math.degrees(ahead[1])) @ R
            ground = self.motion_h(*ahead) @ R
        hz = int(round(0.5 * self.dst_h - self.f * math.tan(math.radians(self.vc.pitch_deg)))) // 2 * 2
        S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
        S_inv = np.linalg.inv(S)

        def warp(src: np.ndarray, conv, w: int, h: int, split: int, border) -> np.ndarray:
            out = np.empty_like(src)
            for H, r0, r1 in ((sky, 0, split), (ground, split, h)):
                T = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, r0], [0.0, 0.0, 1.0]])
                out[r0:r1] = cv2.warpPerspective(src, conv(H) @ T, (w, r1 - r0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                 borderMode=cv2.BORDER_CONSTANT, borderValue=border)
            return out

        return (warp(y, lambda H: H, self.dst_w, self.dst_h, hz, self.fill_y),
                warp(uv, lambda H: S_inv @ H @ S, self.dst_w // 2, self.dst_h // 2, hz // 2, (128, 128)))

    def _expose(self, y: np.ndarray) -> np.ndarray:
        """Auto exposure (brightness only): mean road brightness below
        the horizon in the model's main view → auto_exposure (target Y).
        Uses a gamma curve (lifts shadows without blowing out headlights), gamma clamped to [0.35, 1] (brighten only, never
        darken), smoothed over ≈ 1 s.
        Why: real car cameras raise exposure at night; GTA's night scenes through Remote Play are graded for a TV and
        the road is much darker → at night openpilot barely sees
        lane lines (2026-11-28 round 71: 0 s of lane data at night)."""
        import cv2

        rows, cols = self.model_crops["narrow"]
        r0 = max(0, int(0.5 * self.dst_h))  # below the horizon (pitch 0)
        sl = (slice(r0, max(r0 + 1, rows.stop), 4), slice(max(0, cols.start), cols.stop, 4))
        sub = y[sl]
        fill = getattr(self, "gfill_y", None)
        if fill is not None and fill.shape == y.shape:
            sub = sub[~fill[sl]]  # skip ego-occluded / off-frame areas (those are hole fill or grey)
        mean = float(sub.mean()) if sub.size else 128.0
        mean = min(max(mean, 2.0), 250.0)
        g = math.log(self.auto_exposure / 255.0) / math.log(mean / 255.0)
        g = min(1.0, max(0.35, g))
        self.exp_gamma = g if self.exp_gamma is None else self.exp_gamma + 0.05 * (g - self.exp_gamma)
        if abs(self.exp_gamma - 1.0) < 0.02:
            return y
        lut = np.clip(255.0 * (np.arange(256) / 255.0) ** self.exp_gamma + 0.5, 0, 255).astype(np.uint8)
        return cv2.LUT(y, lut)

    # metres of road ahead that one shown point of the filled area is the mean of
    SMOOTH_M = 8.0

    def _smooth_fill(self, y: np.ndarray, uv: np.ndarray, motion: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
        """The picture with the filled area averaged along the road (returns copies; the history stays sharp): lane lines run
        lengthwise and stay, stones and cracks that would move are gone.

        2026-12-29: the filled road is moved with OUR speed estimate, and openpilot read its own speed back from it. The same
        recorded pictures with the fill moved 3 m/s faster (26 pieces, 14 drives): below 25 km/h openpilot read 1.02 of that
        as real, at 25-55 km/h 0.78. So it confirmed every estimate that was too high (12-19: 60 km/h read for 90 s while
        the car crawled at 12), and the two sources of the speed were one. Without moving texture the reading no longer
        depends on the estimate, lane lines are seen slightly better (0.80 -> 0.81) and the steering wish is steadier
        (0.032 -> 0.029 per picture). Moving the fill slower instead pulled the speed down more and more.

        The average reaches as far back as ahead. Only ahead, a line that does not follow our own path is moved sideways: with
        the car turning 1/125 m more than the road by 0.14-0.27 m, which looks like a tighter curve and made openpilot turn
        still more (2026-12-30, simulator, standing starts in curves: 2.9 instead of 1.2 m off the lane centre).

        First the picture SMOOTH_M / 2 back, then the mean with itself d, 2d and 4d further ahead = 8 steps with 4 warps, at half
        resolution. The last channel counts what was inside the picture.

        Paint across the road is left out of the average and stays sharp (_paint_across)."""
        import cv2

        x0, y0, x1, y1 = self.roi
        ry, ruv = y[y0:y1, x0:x1], uv[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        w, h = (x1 - x0) // 2, (y1 - y0) // 2
        small = cv2.resize(ry, (w, h), interpolation=cv2.INTER_AREA)
        paint = self._paint_across(small, motion)
        q = cv2.merge([small, *cv2.split(ruv), np.full((h, w), 255, np.uint8)])
        if paint is not None:
            q = cv2.multiply(q, cv2.merge([1.0 - 0.94 * paint] * 4), dtype=cv2.CV_8U)
        a, cb, cr, seen = cv2.split(self._along(q, 2, motion))
        a, cb, cr = (cv2.divide(c, seen, scale=255.0) for c in (a, cb, cr))
        a, c = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), cv2.merge([cb, cr])
        if paint is not None:
            full = cv2.resize(paint, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            a, c = cv2.blendLinear(ry, a, full, 1.0 - full), cv2.blendLinear(ruv, c, paint, 1.0 - paint)
        y, uv = y.copy(), uv.copy()
        cv2.copyTo(a, self.gfill_y[y0:y1, x0:x1].view(np.uint8), y[y0:y1, x0:x1])
        cv2.copyTo(c, self.gfill_uv[y0 // 2:y1 // 2, x0 // 2:x1 // 2].view(np.uint8), uv[y0 // 2:y1 // 2, x0 // 2:x1 // 2])
        return y, uv

    def _along(self, q: np.ndarray, px: int, motion: tuple[float, float] | None) -> np.ndarray:
        """Mean of the filled area over SMOOTH_M along the road; q: that area with px picture pixels per pixel."""
        import cv2

        dx, dpsi = motion or (0.0, 0.0)
        bend = max(-0.05, min(0.05, dpsi / dx)) if dx > 0.1 else 0.0  # follow the curve we drive
        full = np.array([[px, 0.0, 0.5 * (px - 1) + self.roi[0]], [0.0, px, 0.5 * (px - 1) + self.roi[1]], [0.0, 0.0, 1.0]])
        inv = np.linalg.inv(full)

        def shifted(d: float) -> np.ndarray:
            return cv2.warpPerspective(q, inv @ self.motion_h(d, d * bend) @ full, (q.shape[1], q.shape[0]),
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        q = shifted(-self.SMOOTH_M / 2)
        for d in (self.SMOOTH_M / 7, self.SMOOTH_M / 3.5, self.SMOOTH_M / 1.75):
            q = cv2.addWeighted(q, 0.5, shifted(d), 0.5, 0.0)
        return q

    PAINT = 1.25  # so much brighter than the mean along the road
    PAINT_M = 1.5  # and so wide: dashes of a lane line, stones and small arrows are not

    def _paint_across(self, small: np.ndarray, motion: tuple[float, float] | None) -> np.ndarray | None:
        """Where the filled area (half size) shows a stop line: 0 to 1; None: nowhere.

        2026-12-30: the average showed ONE stop line as eight pale bars over 8 m, and nothing where the line was. openpilot
        braked right as long as it saw the line ahead of the hidden road and let go over the last 3 m: the nose stood 1 to 2 m past it
        (D408, D412, D413). With the line in its place it asks for up to 0.4 m/s² more there."""
        import cv2

        q = cv2.resize(small, (small.shape[1] // 2, small.shape[0] // 2), interpolation=cv2.INTER_AREA)
        mean, seen = cv2.split(self._along(cv2.merge([q, np.full_like(q, 255)]), 4, motion))
        mean = cv2.divide(mean, seen, scale=255.0)
        over = cv2.compare(q, cv2.addWeighted(mean, self.PAINT, mean, 0.0, 4.0), cv2.CMP_GT) & cv2.compare(seen, 60, cv2.CMP_GT)
        horizon = 0.5 * self.dst_h - self.f * math.tan(math.radians(self.vc.pitch_deg))
        for r0, r1 in zip(cuts := np.linspace(0, len(over), 7).astype(int), cuts[1:]):  # the nearer, the larger
            wide = max(3, int(self.PAINT_M * (self.roi[1] + 4 * int(r0) - horizon) / self.vc.height_m / 4))
            over[r0:r1] = cv2.morphologyEx(over[r0:r1], cv2.MORPH_OPEN, np.ones((1, wide), np.uint8))
        x0, y0 = self.roi[:2]
        hidden = self.gfill_y[y0 + 2::4, x0 + 2::4][: len(over), : over.shape[1]]
        if not over[: len(hidden), : hidden.shape[1]][hidden].any():
            return None
        over = cv2.GaussianBlur(cv2.dilate(over, np.ones((3, 3), np.uint8)), (5, 5), 0)
        return cv2.resize(over, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

    def _fade_fill(self, y: np.ndarray, uv: np.ndarray, a: float) -> None:
        """Fade the filled area by a (0–1) towards the mean colour of the road just beyond its top edge."""
        r0, r1, c0, c1 = self.band
        x0, y0, x1, y1 = self.roi

        def toward(arr: np.ndarray, target) -> np.ndarray:
            # move at least 1 grey level per frame (with a ratio alone, rounding gets stuck within 1/a of the target)
            d = np.asarray(target, np.float32) - arr.astype(np.float32)
            step = np.sign(d) * np.maximum(np.minimum(1.0, np.abs(d)), np.abs(d) * a)
            return np.clip(arr + np.rint(step), 0, 255).astype(np.uint8)

        sub = y[y0:y1, x0:x1]
        np.copyto(sub, toward(sub, float(np.mean(y[r0:r1, c0:c1]))), where=self.gfill_y[y0:y1, x0:x1])
        ux0, uy0, ux1, uy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
        suv = uv[uy0:uy1, ux0:ux1]
        target_uv = uv[r0 // 2:r1 // 2, c0 // 2:c1 // 2].reshape(-1, 2).mean(axis=0)
        np.copyto(suv, toward(suv, target_uv), where=self.gfill_uv[uy0:uy1, ux0:ux1][..., None])

    def _prefill(self, y: np.ndarray, uv: np.ndarray) -> None:
        """First frame with no history yet: shift the visible road 12 m and 24 m ahead backwards along the ground into the
        area hidden by the body (as if we had already driven forward a bit). On a straight road the lane lines join up;
        a grey patch would be taken for a lead car 10–20 m away."""
        import cv2

        x0, y0, x1, y1 = self.roi
        T = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
        S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
        ux0, uy0, ux1, uy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
        Tuv = np.array([[1.0, 0.0, ux0], [0.0, 1.0, uy0], [0.0, 0.0, 1.0]])
        m = self.gfill_y[y0:y1, x0:x1].copy()
        muv = self.gfill_uv[uy0:uy1, ux0:ux1].copy()
        for L in (12.0, 24.0, 36.0):
            if not m.any():
                break
            H = self.motion_h(L, 0.0)
            wy = cv2.warpPerspective(y, H @ T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
            ok = cv2.warpPerspective((~self.gfill_y).astype(np.uint8), H @ T, (x1 - x0, y1 - y0),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0).astype(bool)
            take = m & ok
            y[y0:y1, x0:x1][take] = wy[take]
            m &= ~take
            Huv = np.linalg.inv(S) @ H @ S
            wuv = cv2.warpPerspective(uv, Huv @ Tuv, (ux1 - ux0, uy1 - uy0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE)
            okuv = cv2.warpPerspective((~self.gfill_uv).astype(np.uint8), Huv @ Tuv, (ux1 - ux0, uy1 - uy0),
                                       flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=0).astype(bool)
            tuv = muv & okuv
            uv[uy0:uy1, ux0:ux1][tuv] = wuv[tuv]
            muv &= ~tuv

    # ---------------------------------------------------------------- vehicle upright planes (billboards)
    def billboard_boxes(self, dets, ego: tuple[float, float, float, float], w: int, h: int,
                        max_d: float = 70.0) -> list[tuple[float, float, float, float, float]]:
        """YOLO results → [(x0, y0, x1, y1, d)]: source pixel box +
        horizontal distance from the chase camera (m), farthest first.
        Ground projection flattens anything above the ground: a lead car 10–30 m away keeps only 61–74% of its real height
        in the virtual camera and looks like a patch of road (research_notes/virtual camera view synthesis). Distance as in
        AEB: ground geometry when the contact point is visible; width ratio when hidden by our own car (most of its width
        inside the ego box, box bottom below our roof). Our own car and anything behind the virtual camera are not drawn."""
        from opbridge.aeb import AebConfig, Cam as AebCam, _inside, _iou

        src = self.src
        cfg = AebConfig()
        cam = AebCam(focal=src.focal * w / src.width, width=w, height=h, height_m=src.height_m, pitch_deg=src.pitch_deg)
        d_rear = cam.ground_dist(ego[3] * h)
        if not math.isfinite(d_rear):
            return []
        ego_w_px = max(1.0, (ego[2] - ego[0]) * w)
        out = []
        for name, conf, (x0, y0, x1, y1) in dets:
            if conf < cfg.conf or name not in ("car", "truck", "bus", "person", "motorcycle", "bicycle"):
                continue
            box = (x0 / w, y0 / h, x1 / w, y1 / h)
            if _iou(box, ego) > 0.35 or (box[3] >= ego[3] - 0.03 and abs(0.5 * (box[0] + box[2]) - 0.5 * (ego[0] + ego[2])) < 0.08):
                continue  # our own car
            if _inside(box, ego) > 0.6:
                # mostly inside our own car box (things on the roof, the person in the rear window):
                # 2026-11-20 it was taken for a car 41 m away and pasted on the road straight ahead
                continue
            cx = 0.5 * (x0 + x1)
            ov = max(0.0, min(x1, ego[2] * w) - max(x0, ego[0] * w)) / max(1.0, min(x1 - x0, (ego[2] - ego[0]) * w))
            under_roof = y1 >= ego[1] * h and ego[0] * w <= cx <= ego[2] * w and ov >= cfg.hidden_overlap
            hidden = under_roof and (y1 >= (ego[1] + cfg.hidden_margin) * h or (y1 - y0) < cfg.truncated_hw * (x1 - x0))
            if hidden and name in ("car", "truck", "bus"):
                d = d_rear * ego_w_px / max(1.0, x1 - x0)
            elif hidden or y1 > (ego[3] + 0.02) * h:
                continue  # hidden person / beside or behind us
            else:
                d = cam.ground_dist(y1)
            # convert back to this source camera's pixels (YOLO runs on the same frame: w, h same as src)
            if not math.isfinite(d) or d > max_d or d < self.T + 1.0:
                continue
            out.append((x0 * src.width / w, y0 * src.height / h, x1 * src.width / w, y1 * src.height / h, float(d),
                        bool(hidden)))
        out.sort(key=lambda b: -b[4])
        return out

    def _src_ray_at(self, u: float, v: float, d: float) -> tuple[float, float, float]:
        """Road-coordinate point (X, Y, Z) where the ray through source pixel
        (u, v) is at horizontal distance d (X forward, Y left, Z above ground)."""
        src = self.src
        R = _cam_axes(math.radians(src.pitch_deg))
        rc = np.array([(u - 0.5 * src.width) / src.focal, (v - 0.5 * src.height) / src.focal, 1.0])
        dr = R.T @ rc  # direction in road coordinates
        s = d / dr[0]
        return d, float(s * dr[1]), float(src.height_m + s * dr[2])

    def _dst_of(self, X: float, Y: float, Z: float) -> tuple[float, float] | None:
        R = _cam_axes(math.radians(self.vc.pitch_deg))
        q = R @ np.array([X - self.T, Y, Z - self.vc.height_m])
        if q[2] <= 0.3:
            return None
        return self.f * q[0] / q[2] + 0.5 * self.dst_w, self.f * q[1] / q[2] + 0.5 * self.dst_h

    def _render_billboards(self, y: np.ndarray, uv: np.ndarray, nv12: np.ndarray, boxes, turn: np.ndarray | None = None) -> None:
        """Each box = a plane standing at distance d, perpendicular to forward: four
        corners → virtual camera → plane homography, paste the source box content.
        turn: unturned virtual camera pixel → output pixel (None = camera not turned).
        Boxes whose bottom is hidden by our own car get a strip from the box bottom down to the ground
        (repeating the bottom row, which looks like the lower body), so no car floats in mid-air."""
        import cv2

        src = self.src
        sh, sw = src.height, src.width
        src_y = nv12[:sh]
        src_uv = nv12[sh:].reshape(sh // 2, sw // 2, 2)
        S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
        S_inv = np.linalg.inv(S)
        for x0, y0, x1, y1, d, hidden in boxes:
            pts3 = [self._src_ray_at(u, v, d) for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            if min(p[2] for p in pts3) < -0.5 or max(p[2] for p in pts3) > 5.0:
                # plane below ground or too tall for a car: distance and
                # box don't agree (false detection, occlusion), skip
                continue
            quads = [((x0, y0, x1, y1), pts3)]
            # box bottom off the ground: extend down to the ground (stretch the bottom 2 rows)
            if hidden and pts3[3][2] > 0.2:
                ext = [pts3[3][:2] + (pts3[3][2],), pts3[2][:2] + (pts3[2][2],),
                       (pts3[2][0], pts3[2][1], 0.0), (pts3[3][0], pts3[3][1], 0.0)]
                ext = [ext[0], ext[1], ext[2], ext[3]]
                quads.append(((x0, max(y0, y1 - 2.0), x1, y1), ext))
            for (sx0, sy0, sx1, sy1), p3 in quads:
                dst = [self._dst_of(*p) for p in p3]
                if any(q is None for q in dst):
                    continue
                dpts = np.array(dst, np.float32)
                if turn is not None:
                    dpts = cv2.perspectiveTransform(dpts.reshape(1, -1, 2), turn).reshape(-1, 2)
                bx0, by0 = max(0, int(math.floor(dpts[:, 0].min()))), max(0, int(math.floor(dpts[:, 1].min())))
                bx1 = min(self.dst_w, int(math.ceil(dpts[:, 0].max())) + 1)
                by1 = min(self.dst_h, int(math.ceil(dpts[:, 1].max())) + 1)
                if bx1 - bx0 < 2 or by1 - by0 < 2:
                    continue
                spts = np.array([[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]], np.float32)
                H = cv2.getPerspectiveTransform(dpts, spts)  # output → source
                T = np.array([[1.0, 0.0, bx0], [0.0, 1.0, by0], [0.0, 0.0, 1.0]])
                patch = cv2.warpPerspective(src_y, H @ T, (bx1 - bx0, by1 - by0),
                                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
                cv2.fillConvexPoly(m, np.round(dpts - [bx0, by0]).astype(np.int32), 1)
                mb = m.astype(bool)
                y[by0:by1, bx0:bx1][mb] = patch[mb]
                ux0, uy0, ux1, uy1 = bx0 // 2, by0 // 2, (bx1 + 1) // 2, (by1 + 1) // 2
                Tuv = np.array([[1.0, 0.0, ux0], [0.0, 1.0, uy0], [0.0, 0.0, 1.0]])
                puv = cv2.warpPerspective(src_uv, S_inv @ H @ S @ Tuv, (ux1 - ux0, uy1 - uy0),
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                muv = np.zeros((uy1 - uy0, ux1 - ux0), np.uint8)
                cv2.fillConvexPoly(muv, np.round((dpts - 0.5) / 2.0 - [ux0, uy0]).astype(np.int32), 1)
                mu = muv.astype(bool)
                uv[uy0:uy1, ux0:ux1][mu] = puv[mu]

    def ground_to_dst(self, x: float, y: float) -> tuple[float, float]:
        """Ground point in virtual camera coordinates (x forward, y left, metres) → output pixel (for tests / debugging)."""
        R = _cam_axes(math.radians(self.vc.pitch_deg))
        d = np.array([x, y, -self.vc.height_m])
        q = R @ d
        return self.f * q[0] / q[2] + 0.5 * self.dst_w, self.f * q[1] / q[2] + 0.5 * self.dst_h

    def ground_to_src(self, x: float, y: float) -> tuple[float, float]:
        """Pixel of the same ground point (virtual camera coordinates) in the source frame."""
        u, v, _ = self._project_src(self.src, np.array([x + self.T]), np.array([y + self.vc.y_m]), np.array([0.0]))
        return float(u[0]), float(v[0])


def picture_motion(vy: tuple[float, float] | None, scale: float, dt: float) -> tuple[float, float] | None:
    """(metres, radians left) the road in the picture moves in dt. vy = (speed openpilot gets, yaw rate): that speed is already
    multiplied by the learned speed scale, the virtual camera works in the unscaled geometry (chase camera at height_m).
    With the scaled speed the hole filling was pushed too short (median of 10 drives: the road moved 1.15x further)."""
    if vy is None:
        return None
    return vy[0] / (scale if scale > 0.1 else 1.0) * dt, vy[1] * dt


def sleep_until(t: float, clock=time.monotonic, sleep=time.sleep) -> None:
    """Sleep to the time t in shorter and shorter steps. macOS sleeps too long, the more the longer the sleep (15 ms: 5 ms late,
    30 ms: 7 ms, up to 10); like this 0.3 ms (D374: 19.5 instead of 20 pictures a second with one sleep)."""
    while (left := t - clock()) > 0:
        sleep(0.7 * left if left > 0.0015 else left)


@dataclass
class PictureConfig:
    """When pictures go to openpilot."""

    even: bool = True  # one picture every 50 ms with the road in it moved to that moment; false: the newest picture as it is, at least 48 ms after the last


class EvenClock:
    """When the next picture leaves for openpilot: every step_s, which is what modeld counts for each picture. After a late
    picture it goes on from there and never sends two back to back (see SendPacer).

    Until 2026-12-26 the newest picture was sent as soon as 48 ms had passed: 18.2 a second in 253 drives, 33 or 66 ms apart.
    Recordings through the 1.0 model (16 segments): even pictures with the road moved to that moment (PictureLead) halve the
    noise of the model's own speed (4.8 -> 2.3 %, 16 of 16)."""

    LATE_S = 0.004

    def __init__(self, step_s: float = 0.05, min_gap_s: float = 0.048) -> None:
        self.step_s, self.min_gap_s = step_s, min_gap_s
        self.next: float | None = None
        self.last: float | None = None

    def due(self, now: float) -> float:
        """Time the next picture is meant for (in the past when we are late)."""
        return now if self.next is None else self.next

    def sent(self, now: float) -> float:
        """Record the send time; returns the interval since the previous picture (s; 0 for the first)."""
        gap = 0.0 if self.last is None else now - self.last
        self.last = now
        due = now if self.next is None else self.next
        # a little late (sleep is not exact): keep the beat; really late, or before its time: a new beat from here
        self.next = max(due + self.step_s, now + self.min_gap_s) if 0.0 <= now - due < self.LATE_S else now + self.step_s
        return gap


class PictureLead:
    """How much older (+) or newer (-) than usual a picture is when it is shown, in seconds, plus LEAD_S: the road in it is moved
    by the distance driven in that time. Only the uneven part is taken out: the usual age (mean of the last 5 s without outliers) stays, so
    the delay openpilot's steering is tuned for does not change, and the two clocks may differ by any constant."""

    LEAD_S = 0.010  # a picture now waits for its turn, about this much longer than before
    MAX_S = 0.05  # a stalled stream: do not run ahead of the last picture

    def __init__(self, window: int = 100) -> None:
        self.ages: deque[float] = deque(maxlen=window)

    def seconds(self, due: float, t_picture: float) -> float:
        age = due - t_picture
        self.ages.append(age)
        a = np.fromiter(self.ages, float)
        middle = np.sort(a)[len(a) // 2]  # one of the ages itself: never between two groups, where none is near
        usual = float(a[np.abs(a - middle) <= self.MAX_S].mean())
        return min(self.MAX_S, max(-self.MAX_S, age - usual + self.LEAD_S))


class SendPacer:
    """Frames sent to openpilot are at least gap_s apart, and a late frame doesn't catch up (no back-to-back sends).

    If modeld skips a single VisionIPC frame, that cameraOdometry message is marked invalid (vipc_dropped_frames ≥ 1) →
    locationd inputsOK=False → downstream invalid → selfdrived commIssue ("TAKE CONTROL IMMEDIATELY"). Measured
    2026-11-20: Ratekeeper sent two frames back to back when catching up (19 ms apart) while the big model takes ~34 ms per
    frame → 12% dropped frames, and errors 20% of the time while on standby. Now it waits until ≥ 48 ms since the previous
    frame before sending, then resets. GTA6 runs at 30 fps, so in practice it steadily sends every other frame (~15 Hz)."""

    def __init__(self, gap_s: float = 0.048) -> None:
        self.gap_s = gap_s
        self.last: float | None = None

    def wait_s(self, now: float) -> float:
        return 0.0 if self.last is None else max(0.0, self.last + self.gap_s - now)

    def sent(self, now: float) -> float:
        """Record the send time and return the interval since the previous frame (s; 0 for the first)."""
        gap = 0.0 if self.last is None else now - self.last
        self.last = now
        return gap

