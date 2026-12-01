"""Optical-flow speed: dense optical flow (DIS) on a downscaled road ROI, converted to forward speed and yaw rate with a flat-ground model.

Method:
1. Convert the frame to grayscale and shrink to about 320x180; if the mean absolute difference from the previous frame is tiny -> duplicate frame
   (a 30 fps game in a 60 fps stream): no update, and dt isn't miscounted.
2. DIS dense optical flow, sampled only on a precomputed grid: below the horizon, not on the ego car or HUD, ground distance within range, textured.
3. Each grid point's position in the previous frame is back-projected to the ground as p (ego coordinates); adding the flow and back-projecting gives p'.
   With the vehicle moving forward a = V·dt and turning left b = ω·dt, static ground points satisfy p' ≈ (x − a + b·y, y − b·x).
   Solve (a, b) by IRLS with Huber weights.
4. Yaw rate is also estimated from "horizontal flow near the horizon": for grid points in a thin band below the horizon, subtract the flow caused by forward motion,
   then solve the remaining horizontal component point by point, linearized in b, and take the median.
5. Speed V = a / dt × speed_scale (calibratable: time a known distance or a lap).

Camera parameters (height, pitch, FOV, camera position behind the car) come from CameraModel; the default is the simulator chase camera.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..types import Frame
from .camera_model import CameraModel, EgoCarBox, exclusion_mask


@dataclass
class FlowConfig:
    work_width: int = 320  # working resolution width (height follows the aspect ratio)
    # DIS: MEDIUM with variational refinement off. Synthetic ground test (5-35 m/s): speed error <= 4%, yaw rate error <= 0.7°/s,
    # about 1.5 ms/frame on an M4 Pro; ULTRAFAST takes only 0.7 ms but underestimates by 25-30% at 35 m/s.
    dis_preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    # DIS fine-grained parameters (None = use the preset's value)
    dis_finest_scale: int | None = None
    dis_patch_size: int | None = None
    dis_patch_stride: int | None = None
    dis_grad_iters: int | None = None
    dis_var_iters: int | None = 0
    grid_step: int = 4  # sample grid spacing (working pixels)
    min_grad: float = 6.0  # minimum grid texture (grayscale gradient)
    # Ground grid for speed: from ground_min_deg below the horizon, ground distance min..max (horizontal distance from camera to ground point)
    ground_min_deg: float = 2.5
    min_range_m: float = 6.0  # ground points too close move too far per frame (> 20 px at high speed)
    max_range_m: float = 45.0
    # Horizon band for yaw rate (band_lo..band_hi degrees below the horizon), |x̂| cap
    band_lo_deg: float = 0.6
    band_hi_deg: float = 6.0
    band_max_xhat: float = 0.6
    # Exclusion zones
    hud_rects_norm: list[tuple[float, float, float, float]] = field(
        default_factory=lambda: [(0.0, 0.70, 0.19, 1.0)]  # minimap (including border)
    )
    extra_polys_norm: list[list[tuple[float, float]]] = field(default_factory=list)
    exclude_margin_px: int = 3  # extra margin around exclusion zones (working pixels), avoiding edges dragged by the flow
    # Estimation
    init_quantile: float = 0.7  # initial forward value: weighted quantile (low outliers are more common, so take 70%)
    tukey_rel: float = 0.2  # Tukey biweight scale = 20% of the forward value
    tukey_min_m: float = 0.03  # ...but at least 3 cm (at low speed)
    irls_iters: int = 6
    min_points: int = 40
    min_inlier_frac: float = 0.15
    speed_scale: float = 1.0
    yaw_scale: float = 1.0
    ema_alpha: float = 1.0  # 1 = no smoothing (better left to the downstream Kalman filter)
    # Frame timing
    dup_thresh: float = 0.25  # mean absolute difference (grayscale) below this -> duplicate frame
    # Duplicate frames reuse the previous estimate (the stream sends each game frame twice), but only for this long: a picture that never changes = the car has stopped -> 0.
    # 2026-11-23 simulator: hit a concrete block at 8.7 m/s and stopped instantly; every frame after was identical -> speed estimate stuck at 8.7 m/s for 80 s,
    # and stuck recovery (which needs to see speed ≈ 0) never triggered. In 155 real-game runs speed also froze for 2-5 s 16 times (camera odometry ≈ 0)
    static_after_s: float = 0.5
    dt_min_s: float = 0.008
    dt_max_s: float = 0.25
    nominal_dt_s: float = 1.0 / 30.0


@dataclass
class FlowResult:
    valid: bool
    v_mps: float | None = None
    yaw_rate_rps: float | None = None
    yaw_rate_ground_rps: float | None = None  # yaw rate from the ground least squares (diagnostics)
    dt_s: float = 0.0
    duplicate: bool = False
    n_points: int = 0
    n_band: int = 0
    inlier_frac: float = 0.0
    residual_m: float = 0.0
    confidence: float = 0.0
    t_capture_ns: int = 0
    ms: float = 0.0
    reason: str = ""
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def speed_mps(self) -> float | None:
        return self.v_mps

    def plan_fields(self) -> dict[str, Any]:
        return {"v_est": self.v_mps if self.valid else None}


class FlowSpeedEstimator:
    """Optical flow -> forward speed (m/s) and yaw rate (rad/s, left positive). process(frame or image, t_ns) -> FlowResult."""

    def __init__(self, cam: CameraModel | None = None, cfg: FlowConfig | None = None, car: EgoCarBox | None = None) -> None:
        self.cfg = cfg or FlowConfig()
        self.cam0 = cam or CameraModel.sim_chase()
        self.car = car if car is not None else EgoCarBox()
        self.dis = self._make_dis(self.cfg)
        self._key: tuple | None = None
        self.prev: np.ndarray | None = None
        self.prev_t_ns: int | None = None
        self.last: FlowResult | None = None
        self._v_ema: float | None = None
        self._w_ema: float | None = None

    @staticmethod
    def _make_dis(c: FlowConfig):
        dis = cv2.DISOpticalFlow_create(c.dis_preset)
        if c.dis_finest_scale is not None:
            dis.setFinestScale(int(c.dis_finest_scale))
        if c.dis_patch_size is not None:
            dis.setPatchSize(int(c.dis_patch_size))
        if c.dis_patch_stride is not None:
            dis.setPatchStride(int(c.dis_patch_stride))
        if c.dis_grad_iters is not None:
            dis.setGradientDescentIterations(int(c.dis_grad_iters))
        if c.dis_var_iters is not None:
            dis.setVariationalRefinementIterations(int(c.dis_var_iters))
        return dis

    def set_camera(self, cam: CameraModel) -> None:
        """Change camera parameters (e.g. pitch from online calibration); the grid is recomputed on the next frame, the previous image is kept (speed continues)."""
        self.cam0 = cam
        self._key = None

    # ------------------------------------------------------------ grid (cached per picture size)
    def _setup(self, w: int, h: int) -> None:
        c = self.cfg
        ww = int(c.work_width)
        wh = int(round(ww * h / w))
        key = (w, h, ww, wh)
        if key == self._key:
            return
        cam = self.cam0.scaled(w, h).scaled(ww, wh)
        self.cam = cam
        self.work_wh = (ww, wh)
        valid = exclusion_mask(cam, self.car, c.hud_rects_norm, c.extra_polys_norm)
        if c.exclude_margin_px > 0:
            k = 2 * c.exclude_margin_px + 1
            valid = cv2.erode(valid, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        self.valid_mask = valid
        s = c.grid_step
        us, vs = np.meshgrid(np.arange(s // 2, ww - 1, s), np.arange(s // 2, wh - 1, s))
        us, vs = us.ravel(), vs.ravel()
        ok = (valid[vs, us] > 0) & (us > 1) & (vs > 1) & (us < ww - 2) & (vs < wh - 2)
        us, vs = us[ok], vs[ok]
        uv = np.stack([us, vs], axis=1).astype(np.float64)
        g, gok = cam.image_to_ground(uv, max_range_m=1e6)
        cx, cy = cam.principal
        # Angle below the horizon (degrees)
        rays = cam.pixel_rays(uv)
        dep = np.degrees(np.arctan2(-rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])))
        rng = np.hypot(g[:, 0] - cam.C[0], g[:, 1] - cam.C[1])
        ground = gok & (dep >= c.ground_min_deg) & (rng >= c.min_range_m) & (rng <= c.max_range_m)
        xhat = (us - cx) / cam.fx
        band = gok & (dep >= c.band_lo_deg) & (dep <= c.band_hi_deg) & (np.abs(xhat) <= c.band_max_xhat)
        self.g_u, self.g_v, self.g_xy = us[ground], vs[ground], g[ground]
        self.b_u, self.b_v, self.b_xy = us[band], vs[band], g[band]
        # Yaw-rate linearization: pixel displacement of ground points under (a=0, b=ε)
        eps = 1e-3
        p = self.b_xy
        moved = np.stack([p[:, 0] + eps * p[:, 1], p[:, 1] - eps * p[:, 0]], axis=1)
        uv0, _ = cam.ground_to_image(p)
        uv1, _ = cam.ground_to_image(moved)
        self.b_du_db = (uv1[:, 0] - uv0[:, 0]) / eps
        self._key = key

    # ------------------------------------------------------------ main flow
    def reset(self) -> None:
        self.prev = None
        self.prev_t_ns = None
        self.last = None
        self._v_ema = None
        self._w_ema = None

    def process(self, frame: Frame | np.ndarray, t_ns: int | None = None) -> FlowResult:
        t0 = time.perf_counter()
        c = self.cfg
        if isinstance(frame, Frame):
            gray = frame.gray()
            # Prefer "time the content first appeared": with a 30 fps game streamed at 60 fps and sampled at 20 Hz,
            # decode time differences are a fixed ~50 ms, but the real picture time difference is 33 or 67 ms; using it directly makes the speed estimate jump ±33%.
            if t_ns is None:
                t_ns = frame.t_source_ns or frame.t_capture_ns
        else:
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if t_ns is None:
            t_ns = time.monotonic_ns()
        h, w = gray.shape[:2]
        self._setup(w, h)
        small = cv2.resize(gray, self.work_wh, interpolation=cv2.INTER_AREA)

        if self.prev is None or self.prev.shape != small.shape:
            self.prev, self.prev_t_ns = small, t_ns
            return self._finish(FlowResult(False, t_capture_ns=t_ns, reason="first_frame"), t0)
        mad = float(cv2.norm(small, self.prev, cv2.NORM_L1)) / small.size
        if mad < c.dup_thresh:
            # Duplicate frame: reuse the previous estimate, don't update the reference frame
            r = FlowResult(False, t_capture_ns=t_ns, duplicate=True, reason="duplicate")
            if self.prev_t_ns is not None and (t_ns - self.prev_t_ns) / 1e9 >= c.static_after_s:
                r.valid, r.v_mps, r.yaw_rate_rps, r.confidence, r.reason = True, 0.0, 0.0, 1.0, "static"
            elif self.last is not None and self.last.valid:
                r.valid, r.v_mps, r.yaw_rate_rps, r.confidence = True, self.last.v_mps, self.last.yaw_rate_rps, self.last.confidence
            return self._finish(r, t0)
        dt = (t_ns - self.prev_t_ns) / 1e9 if self.prev_t_ns is not None else c.nominal_dt_s
        if not (c.dt_min_s <= dt <= c.dt_max_s):
            dt = c.nominal_dt_s if dt < c.dt_min_s else dt
        if dt > c.dt_max_s:
            self.prev, self.prev_t_ns = small, t_ns
            return self._finish(FlowResult(False, t_capture_ns=t_ns, dt_s=dt, reason="gap"), t0)

        flow = self.dis.calc(self.prev, small, None)
        res = self._estimate(self.prev, flow, dt)
        res.t_capture_ns = t_ns
        self.prev, self.prev_t_ns = small, t_ns
        return self._finish(res, t0)

    def _finish(self, r: FlowResult, t0: float) -> FlowResult:
        r.ms = (time.perf_counter() - t0) * 1e3
        if not r.duplicate:
            self.last = r
        return r

    def _texture(self, img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        im = img.astype(np.int16)
        gx = np.abs(im[v, u + 1] - im[v, u - 1])
        gy = np.abs(im[v + 1, u] - im[v - 1, u])
        return np.maximum(gx, gy).astype(np.float32)

    def _band_yaw(self, prev: np.ndarray, flow: np.ndarray, a: float) -> tuple[float | None, int]:
        """Horizontal flow in the horizon band -> per-frame yaw angle b (after subtracting the horizontal flow from forward motion a, solve point by point linearized in b and take the median)."""
        c = self.cfg
        if not len(self.b_u):
            return None, 0
        tb = self._texture(prev, self.b_u, self.b_v) >= c.min_grad
        bu, bv, bp, bk = self.b_u[tb], self.b_v[tb], self.b_xy[tb], self.b_du_db[tb]
        if len(bu) < 10:
            return None, len(bu)
        uv_t, _ = self.cam.ground_to_image(np.stack([bp[:, 0] - a, bp[:, 1]], axis=1))
        du_trans = uv_t[:, 0] - bu
        du = flow[bv, bu, 0]
        ok = np.abs(bk) > 1e-6
        if np.count_nonzero(ok) < 10:
            return None, len(bu)
        return float(np.median((du[ok] - du_trans[ok]) / bk[ok])), len(bu)

    @staticmethod
    def _wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
        o = np.argsort(x)
        cw = np.cumsum(w[o])
        return float(x[o][min(len(x) - 1, int(np.searchsorted(cw, q * cw[-1])))])

    def _estimate(self, prev: np.ndarray, flow: np.ndarray, dt: float) -> FlowResult:
        """Displacement of back-projected ground points -> (a, b).

        Where texture is weak or there is moire (far texture undersampled), DIS underestimates displacement, and this error is one-sided
        (always toward 0). Monotonic robust estimators like Huber get pulled down 20-30% (measured in the simulator), so instead:
        start from the weighted 70th percentile of per-point forward values (30th when reversing), then run Tukey biweight (redescending) IRLS,
        which sets outlier weights to zero.
        """
        c = self.cfg
        cam = self.cam
        res = FlowResult(False, dt_s=dt)
        tex = self._texture(prev, self.g_u, self.g_v)
        sel = tex >= c.min_grad
        u, v, p = self.g_u[sel], self.g_v[sel], self.g_xy[sel]
        res.n_points = int(len(u))
        if len(u) < c.min_points:
            res.reason = "too_few_points"
            return res
        f = flow[v, u]
        q, ok = cam.image_to_ground(np.stack([u + f[:, 0], v + f[:, 1]], axis=1), max_range_m=1e6)
        p, q = p[ok], q[ok]
        if len(p) < c.min_points:
            res.reason = "too_few_points"
            return res
        d = q - p
        rng = np.hypot(p[:, 0] - cam.C[0], p[:, 1] - cam.C[1])
        wr = 1.0 / (1.0 + (rng / 12.0) ** 2)  # far points have larger back-projection error (roughly proportional to distance squared) -> lower weight

        # Initial value: weighted quantile of forward values (b ≈ 0) -> horizon-band yaw -> quantile once more
        def a_quantile(b: float) -> float:
            ai = -(d[:, 0] - b * p[:, 1])
            qq = c.init_quantile if np.median(ai) >= 0 else 1.0 - c.init_quantile
            return self._wquantile(ai, wr, qq)

        a0 = a_quantile(0.0)
        b_band, nb = self._band_yaw(prev, flow, a0)
        b0 = b_band if b_band is not None else 0.0
        a0 = a_quantile(b0)

        # Tukey biweight IRLS: dx = −a + b·y, dy = −b·x
        A = np.zeros((2 * len(p), 2))
        A[0::2, 0] = -1.0
        A[0::2, 1] = p[:, 1]
        A[1::2, 1] = -p[:, 0]
        y = d.reshape(-1)
        w0 = np.repeat(wr, 2)
        sol = np.array([a0, b0])
        rn = np.zeros(len(p))
        scale = c.tukey_min_m
        for _ in range(max(1, c.irls_iters)):
            r = (y - A @ sol).reshape(-1, 2)
            rn = np.hypot(r[:, 0], r[:, 1])
            scale = max(c.tukey_rel * abs(sol[0]), c.tukey_min_m)
            uu = np.minimum(rn / scale, 1.0)
            wt = w0 * np.repeat((1.0 - uu * uu) ** 2, 2)
            if wt.sum() < 1e-9:
                break
            sw = np.sqrt(wt)
            sol, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        a, b = float(sol[0]), float(sol[1])
        inl = rn <= scale
        res.inlier_frac = float(np.sum(wr[inl]) / max(np.sum(wr), 1e-9))
        res.residual_m = float(np.median(rn[inl])) if np.any(inl) else float(np.median(rn))
        v_mps = a / dt * c.speed_scale
        w_ground = b / dt * c.yaw_scale
        res.yaw_rate_ground_rps = w_ground

        # Yaw rate: horizontal flow near the horizon (subtract the forward component using the final a)
        b_band, nb = self._band_yaw(prev, flow, a)
        res.n_band = nb
        w_band = None if b_band is None else b_band / dt * c.yaw_scale
        yaw = w_band if w_band is not None else w_ground

        if c.ema_alpha < 1.0 and self._v_ema is not None:
            v_mps = (1 - c.ema_alpha) * self._v_ema + c.ema_alpha * v_mps
            yaw = (1 - c.ema_alpha) * (self._w_ema or 0.0) + c.ema_alpha * yaw
        self._v_ema, self._w_ema = v_mps, yaw
        res.v_mps = v_mps
        res.yaw_rate_rps = yaw
        res.valid = res.inlier_frac >= c.min_inlier_frac
        if not res.valid:
            res.reason = f"low_inliers({res.inlier_frac:.2f})"
        res.confidence = float(min(1.0, len(p) / 300.0) ** 0.5 * min(1.0, res.inlier_frac / 0.6))
        res.debug = {"a_m": a, "b_rad": b, "a_init": a0, "w_band": w_band, "w_ground": w_ground}
        return res

    # ------------------------------------------------------------ overlay
    def draw(self, img: np.ndarray, res: FlowResult) -> np.ndarray:
        h, w = img.shape[:2]
        if self._key is not None:
            ww, wh = self.work_wh
            sx, sy = w / ww, h / wh
            for u, v in zip(self.g_u[::7], self.g_v[::7]):
                cv2.circle(img, (int(u * sx), int(v * sy)), 1, (90, 90, 90), -1)
        if res.valid and res.v_mps is not None:
            txt = f"flow v={res.v_mps * 3.6:5.1f} km/h  yaw={math.degrees(res.yaw_rate_rps or 0.0):+5.1f} deg/s  c{res.confidence:.2f}"
        else:
            txt = f"flow -- {res.reason}"
        org = (int(0.2 * w), h - 12)  # right of the minimap (bottom left)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img
