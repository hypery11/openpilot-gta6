"""光流測速：縮小的路面 ROI 上算稠密光流（DIS），用平地模型換算前進速度與偏航率。

做法：
1. 影格轉灰階、縮到約 320×180；與上一張的平均絕對差太小 → 視為重複影格（60 fps 串流裡的 30 fps 遊戲），
   不更新、也不把 dt 算錯。
2. DIS 稠密光流；只在預先算好的格點取樣：地平線以下、不在自車與 HUD 上、地面距離在範圍內、有紋理。
3. 每個格點在上一張影格的位置反投影到地面得 p（自車座標），加上光流後再反投影得 p'。
   車輛前進 a = V·dt、左轉 b = ω·dt 時，靜止地面點滿足 p' ≈ (x − a + b·y, y − b·x)。
   以 Huber 權重的 IRLS 解 (a, b)。
4. 偏航率另由「地平線附近的水平光流」估計：地平線下方一小帶的格點，先扣掉前進造成的流，
   剩下的水平分量對 b 線性化逐點求解，取中位數。
5. 速度 V = a / dt × speed_scale（可校正：計時通過已知距離或繞圈）。

相機參數（高度、俯角、FOV、相機在車後的位置）來自 CameraModel；預設是模擬器追尾鏡頭。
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
    work_width: int = 320  # 工作解析度寬（高依畫面比例）
    # DIS：MEDIUM 但關掉變分精修。合成地面測試（5–35 m/s）：速度誤差 ≤ 4%、偏航率誤差 ≤ 0.7°/s，
    # M4 Pro 約 1.5 ms/張；ULTRAFAST 只要 0.7 ms 但 35 m/s 時低估 25–30%。
    dis_preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    # DIS 細部參數（None = 用 preset 的值）
    dis_finest_scale: int | None = None
    dis_patch_size: int | None = None
    dis_patch_stride: int | None = None
    dis_grad_iters: int | None = None
    dis_var_iters: int | None = 0
    grid_step: int = 4  # 取樣格點間距（工作像素）
    min_grad: float = 6.0  # 格點紋理（灰階梯度）下限
    # 速度用的地面格點：地平線以下 ground_min_deg 度起、地面距離 min..max（相機到地面點的水平距離）
    ground_min_deg: float = 2.5
    min_range_m: float = 6.0  # 太近的地面點每張影格位移太大（高速時 > 20 px）
    max_range_m: float = 45.0
    # 偏航率用的地平線帶（地平線以下 band_lo..band_hi 度）、|x̂| 上限
    band_lo_deg: float = 0.6
    band_hi_deg: float = 6.0
    band_max_xhat: float = 0.6
    # 排除區
    hud_rects_norm: list[tuple[float, float, float, float]] = field(
        default_factory=lambda: [(0.0, 0.70, 0.19, 1.0)]  # 小地圖（含邊框）
    )
    extra_polys_norm: list[list[tuple[float, float]]] = field(default_factory=list)
    exclude_margin_px: int = 3  # 排除區再外擴（工作像素），避開邊緣被光流拖曳
    # 估計
    init_quantile: float = 0.7  # 前進量初值：加權分位數（偏小的離群點較多，所以取 70%）
    tukey_rel: float = 0.2  # Tukey biweight 尺度 = 前進量的 20%
    tukey_min_m: float = 0.03  # …但不小於 3 cm（低速時）
    irls_iters: int = 6
    min_points: int = 40
    min_inlier_frac: float = 0.15
    speed_scale: float = 1.0
    yaw_scale: float = 1.0
    ema_alpha: float = 1.0  # 1 = 不平滑（建議交給下游的卡爾曼濾波）
    # 影格時間
    dup_thresh: float = 0.25  # 平均絕對差（灰階）低於此值 → 重複影格
    # 重複影格沿用上一個估計（串流把同一張遊戲畫面送兩次），但只到這麼久：畫面一直完全不變 = 車停住了 → 0。
    # 2026-11-23 模擬器：8.7 m/s 撞上水泥墩瞬間停住，之後每張都一樣 → 車速估計停在 8.7 m/s 80 s，
    # 卡住脫困（要看到車速 ≈ 0）永遠不觸發。實機 155 趟裡也有 16 次車速凍住 2–5 s（相機里程計 ≈ 0）
    static_after_s: float = 0.5
    dt_min_s: float = 0.008
    dt_max_s: float = 0.25
    nominal_dt_s: float = 1.0 / 30.0


@dataclass
class FlowResult:
    valid: bool
    v_mps: float | None = None
    yaw_rate_rps: float | None = None
    yaw_rate_ground_rps: float | None = None  # 地面最小平方法得到的偏航率（診斷用）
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
    """光流 → 前進速度（m/s）與偏航率（rad/s，左正）。process(frame 或 影像, t_ns) → FlowResult。"""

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
        """換相機參數（例：線上校正的俯角）；下一張重算格點，上一張影像保留（車速不中斷）。"""
        self.cam0 = cam
        self._key = None

    # ------------------------------------------------------------ 格點（依畫面大小快取）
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
        # 地平線以下的角度（度）
        rays = cam.pixel_rays(uv)
        dep = np.degrees(np.arctan2(-rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])))
        rng = np.hypot(g[:, 0] - cam.C[0], g[:, 1] - cam.C[1])
        ground = gok & (dep >= c.ground_min_deg) & (rng >= c.min_range_m) & (rng <= c.max_range_m)
        xhat = (us - cx) / cam.fx
        band = gok & (dep >= c.band_lo_deg) & (dep <= c.band_hi_deg) & (np.abs(xhat) <= c.band_max_xhat)
        self.g_u, self.g_v, self.g_xy = us[ground], vs[ground], g[ground]
        self.b_u, self.b_v, self.b_xy = us[band], vs[band], g[band]
        # 偏航率線性化：地面點在 (a=0, b=ε) 下的像素位移
        eps = 1e-3
        p = self.b_xy
        moved = np.stack([p[:, 0] + eps * p[:, 1], p[:, 1] - eps * p[:, 0]], axis=1)
        uv0, _ = cam.ground_to_image(p)
        uv1, _ = cam.ground_to_image(moved)
        self.b_du_db = (uv1[:, 0] - uv0[:, 0]) / eps
        self._key = key

    # ------------------------------------------------------------ 主流程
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
            # 優先用「內容首次出現時間」：30 fps 遊戲以 60 fps 串流、再以 20 Hz 取樣時，
            # 解碼時間差固定約 50 ms，但實際畫面時間差是 33 或 67 ms，直接用會讓車速估計 ±33% 跳動。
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
            # 重複影格：沿用上一個估計，不更新參考影格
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
        """地平線帶的水平光流 → 每張影格的偏航角 b（扣掉前進 a 造成的水平流後，對 b 線性化逐點求解取中位數）。"""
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
        """地面點反投影的位移 → (a, b)。

        紋理弱或有疊紋（遠處貼圖取樣不足）的地方，DIS 會把位移估得偏小，而且這種錯誤是單邊的
        （都往 0 偏）。Huber 這類單調的穩健估計會被拉低 20–30%（模擬器實測），所以改用：
        以每點前進量的加權 70 百分位數當初值（倒車時取 30），再做 Tukey biweight（重降型）IRLS，
        離群點的權重直接歸零。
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
        wr = 1.0 / (1.0 + (rng / 12.0) ** 2)  # 遠處反投影誤差大（約與距離平方成正比）→ 降權

        # 初值：前進量的加權分位數（b ≈ 0）→ 地平線帶偏航 → 再取一次分位數
        def a_quantile(b: float) -> float:
            ai = -(d[:, 0] - b * p[:, 1])
            qq = c.init_quantile if np.median(ai) >= 0 else 1.0 - c.init_quantile
            return self._wquantile(ai, wr, qq)

        a0 = a_quantile(0.0)
        b_band, nb = self._band_yaw(prev, flow, a0)
        b0 = b_band if b_band is not None else 0.0
        a0 = a_quantile(b0)

        # Tukey biweight IRLS：dx = −a + b·y、dy = −b·x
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

        # 偏航率：地平線附近的水平光流（用最後的 a 扣前進分量）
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

    # ------------------------------------------------------------ 疊圖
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
        org = (int(0.2 * w), h - 12)  # 小地圖（左下）右邊
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img
