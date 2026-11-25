"""橫向控制：曲率空間的 pure pursuit ＋ 路徑曲率前饋 → 搖桿 X。

輸入可以是（依優先順序）：
  1. 模型直接給的期望曲率（openpilot desiredCurvature，已含延遲補償）
  2. 自車座標路徑 path_xy（x 前、y 左）→ pure pursuit
  3. 車道（橫向偏移、航向、曲率）→ 轉成二次路徑 → pure pursuit
  4. 只有航向誤差（小地圖）→ 以前瞻距離換算曲率
輸出 steer ∈ [-1, 1]（+ = 右），已含側向加速度/急動度限制、搖桿迴轉率限制、反向死區補償。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .vehicle import GainTable


@dataclass
class LateralConfig:
    t_lookahead_s: float = 0.9  # 前瞻時間（有延遲補償時 0.8–1.0 s；關閉補償時建議 1.3–1.6 s）
    l_min_m: float = 8.0
    l_max_m: float = 45.0
    k_fb: float = 0.7  # 前瞻點回授權重（有前饋時）
    theta_loop_s: float = 0.25  # 指令到看見效果的總死時間（latency_test 實測後覆寫）
    theta_cmd_s: float = 0.10  # 其中「指令送出 → 遊戲車輛開始反應」的部分
    smooth_s: float = 0.22  # 遊戲轉向平滑時間常數
    compensate_lag: bool = True  # 用指令歷史預測指令生效時的自車位姿（Smith 預估器式）
    max_lat_accel: float = 6.0  # m/s²（遊戲車抓地力高；舒適度交給縱向的彎道限速）
    max_lat_jerk: float = 8.0  # m/s³
    max_curvature: float = 0.2  # 1/m
    stick_slew_per_s: float = 3.0  # 每秒最多 3 個滿行程
    stick_max: float = 1.0
    deadzone: float = 0.0  # 遊戲搖桿死區（0..1），反向補償
    # 非線性搖桿的反向曲線：[[搖桿量, 轉向效果比例], ...]，效果比例 = 該搖桿量的穩態曲率 ÷ 滿舵曲率（0..1、遞增）。
    # GTA6 的左搖桿小推桿幾乎不轉（tools/steer_cal.py 量測）。有設定時 gains(v) 代表「滿舵曲率」，取代 deadzone。
    steer_curve: list = field(default_factory=list)
    dither: bool = False  # 以 sigma-delta 抖動取得次階解析度
    dither_step: float = 1.0 / 127.0
    min_speed_mps: float = 1.0  # 低於此速度不做側向加速度限制換算
    gains: GainTable = field(default_factory=GainTable)


@dataclass
class LateralDebug:
    mode: str = "none"
    lookahead_m: float = 0.0
    k_target: float = 0.0
    k_pp: float = 0.0
    k_ff: float = 0.0
    k_cmd: float = 0.0
    gain: float = 0.0
    target_xy: tuple[float, float] | None = None


def path_point_at_arclength(path_xy: np.ndarray, s: float) -> tuple[float, float] | None:
    """沿路徑取弧長 s 處的點（路徑從自車附近開始）。"""
    if path_xy is None or len(path_xy) < 2:
        return None
    p = np.asarray(path_xy, dtype=np.float64)
    p = p[p[:, 0] > -1.0]  # 去掉車後的點
    if len(p) < 2:
        return None
    seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if s >= cum[-1]:
        # 超出路徑長度：沿最後一段方向外插
        d = p[-1] - p[-2]
        n = np.hypot(*d)
        if n < 1e-6:
            return float(p[-1, 0]), float(p[-1, 1])
        extra = s - cum[-1]
        q = p[-1] + d / n * extra
        return float(q[0]), float(q[1])
    i = int(np.searchsorted(cum, s) - 1)
    i = max(0, min(i, len(seg) - 1))
    t = 0.0 if seg[i] < 1e-9 else (s - cum[i]) / seg[i]
    q = p[i] + (p[i + 1] - p[i]) * t
    return float(q[0]), float(q[1])


def path_curvature_at(path_xy: np.ndarray, s: float, window_m: float = 6.0) -> float:
    """以三點法估計弧長 s 附近的路徑曲率（左正）。"""
    a = path_point_at_arclength(path_xy, max(0.0, s - window_m))
    b = path_point_at_arclength(path_xy, s)
    c = path_point_at_arclength(path_xy, s + window_m)
    if a is None or b is None or c is None:
        return 0.0
    return three_point_curvature(a, b, c)


def three_point_curvature(a, b, c) -> float:
    ax, ay = a
    bx, by = b
    cx, cy = c
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    d_ab = math.hypot(bx - ax, by - ay)
    d_bc = math.hypot(cx - bx, cy - by)
    d_ca = math.hypot(ax - cx, ay - cy)
    den = d_ab * d_bc * d_ca
    if den < 1e-9:
        return 0.0
    return 2.0 * cross / den


def lane_to_path(offset_m: float, heading_rad: float, curvature: float, length_m: float = 60.0, n: int = 31) -> np.ndarray:
    """車道中心線（相對自車）：y(x) = offset + tan(heading)·x + ½·κ·x²。"""
    x = np.linspace(0.0, length_m, n)
    y = offset_m + math.tan(heading_rad) * x + 0.5 * curvature * x * x
    return np.stack([x, y], axis=1)


def pure_pursuit_curvature(x: float, y: float) -> float:
    d2 = x * x + y * y
    if d2 < 1e-6:
        return 0.0
    return 2.0 * y / d2


def transform_path(path_xy: np.ndarray, dx: float, dy: float, dpsi: float) -> np.ndarray:
    """把舊座標系的路徑轉到「位移 (dx, dy)、轉了 dpsi」之後的新自車座標系。"""
    p = np.asarray(path_xy, dtype=np.float64)
    c, s = math.cos(dpsi), math.sin(dpsi)
    qx, qy = p[:, 0] - dx, p[:, 1] - dy
    return np.stack([c * qx + s * qy, -s * qx + c * qy], axis=1)


class LagCompensator:
    """用指令歷史預測自車從「影格對應的遊戲時刻」到「現在送出的指令生效時刻」的位移。

    時間軸：影格在 t_capture 解碼完成，畫面對應遊戲時間 t_g = t_capture − θ_vid，
    其中 θ_vid = θ_loop − θ_cmd（影像管線的延遲）；現在送出的指令在 t_e = now + θ_cmd 生效。
    車輛實際曲率模型：κ_act(t) = 一階平滑(τ = smooth_s)( k_cmd(t − θ_cmd) )。
    在 [t_g, t_e] 上以定速 v 積分得到 (dx, dy, dψ)。
    """

    def __init__(self, cfg: LateralConfig) -> None:
        self.cfg = cfg
        self.hist: deque[tuple[float, float]] = deque(maxlen=900)  # (t_send_s, k_cmd)

    def reset(self) -> None:
        self.hist.clear()

    def record(self, t_s: float, k_cmd: float) -> None:
        self.hist.append((t_s, k_cmd))

    def predict(self, t_now_s: float, t_capture_s: float, v: float, dt: float = 1 / 120) -> tuple[float, float, float]:
        c = self.cfg
        if not self.hist:
            return 0.0, 0.0, 0.0
        theta_vid = max(0.0, c.theta_loop_s - c.theta_cmd_s)
        t_g = t_capture_s - theta_vid
        t_e = t_now_s + c.theta_cmd_s
        if t_e <= t_g:
            return 0.0, 0.0, 0.0
        times = np.fromiter((h[0] for h in self.hist), float, len(self.hist))
        ks = np.fromiter((h[1] for h in self.hist), float, len(self.hist))
        t0 = t_g - 4.0 * max(c.smooth_s, 0.05)  # 讓平滑器先收斂
        grid = np.arange(t0, t_e, dt)
        idx = np.searchsorted(times, grid - c.theta_cmd_s, side="right") - 1
        k_in = np.where(idx >= 0, ks[np.clip(idx, 0, None)], 0.0)
        a = dt / max(c.smooth_s, 1e-3)
        kappa = k_in[0]
        x = y = psi = 0.0
        for t, k in zip(grid, k_in):
            kappa += (k - kappa) * a
            if t >= t_g:
                psi += v * kappa * dt
                x += v * math.cos(psi) * dt
                y += v * math.sin(psi) * dt
        return x, y, psi


class LateralController:
    def __init__(self, cfg: LateralConfig | None = None) -> None:
        self.cfg = cfg or LateralConfig()
        self.lag = LagCompensator(self.cfg)
        self.k_prev = 0.0
        self.u_prev = 0.0
        self._dither_acc = 0.0
        self.debug = LateralDebug()

    def reset(self) -> None:
        self.k_prev = 0.0
        self.u_prev = 0.0
        self._dither_acc = 0.0
        self.lag.reset()

    def target_curvature(
        self,
        v: float,
        *,
        curvature: float | None = None,
        path_xy: np.ndarray | None = None,
        lane: tuple[float, float, float] | None = None,
        heading_err: float | None = None,
        t_now_s: float | None = None,
        t_capture_s: float | None = None,
    ) -> tuple[float, str]:
        """依可用資訊算出目標曲率（左正）。回傳（κ, 模式）。

        t_now_s / t_capture_s（time.monotonic 秒）有給且 compensate_lag 時，
        路徑與航向會先轉到「指令生效時刻」的預測自車座標系。
        """
        c = self.cfg
        v_eff = max(v, 1.0)
        la = float(np.clip(c.t_lookahead_s * v_eff, c.l_min_m, c.l_max_m))
        self.debug.lookahead_m = la
        if curvature is not None and math.isfinite(curvature):
            return float(curvature), "curvature"  # 模型已自行處理延遲（expected-delay 輸入）
        comp = c.compensate_lag and t_now_s is not None and t_capture_s is not None
        dx = dy = dpsi = 0.0
        if comp:
            dx, dy, dpsi = self.lag.predict(t_now_s, t_capture_s, v)
        if path_xy is None and lane is not None:
            path_xy = lane_to_path(*lane)
        if path_xy is not None and len(path_xy) >= 2:
            if comp:
                path_xy = transform_path(path_xy, dx, dy, dpsi)
            tgt = path_point_at_arclength(path_xy, la)
            if tgt is not None:
                self.debug.target_xy = tgt
                k_pp = pure_pursuit_curvature(*tgt)
                k_path_la = path_curvature_at(path_xy, la)
                s_ff = v_eff * (c.smooth_s if comp else c.theta_loop_s + c.smooth_s)
                k_ff = path_curvature_at(path_xy, min(la, s_ff) + 0.1)
                self.debug.k_pp, self.debug.k_ff = k_pp, k_ff
                k = k_ff + c.k_fb * (k_pp - k_path_la)
                return k, "path"
        if heading_err is not None and math.isfinite(heading_err):
            # 前瞻點在航向誤差方向、距離 la：κ = 2 sin(α) / la
            k = 2.0 * math.sin(heading_err - dpsi) / la
            self.debug.k_pp = k
            return k, "heading"
        return 0.0, "none"

    def update(self, v: float, dt: float, k_target: float, t_now_s: float | None = None) -> float:
        """目標曲率 → 搖桿 steer（+ = 右）。t_now_s 有給時記錄到延遲補償的指令歷史。"""
        c = self.cfg
        v_eff = max(v, c.min_speed_mps)
        # 曲率限制：側向加速度、絕對上限
        k_lim = min(c.max_curvature, c.max_lat_accel / (v_eff * v_eff))
        k = float(np.clip(k_target, -k_lim, k_lim))
        # 急動度限制（曲率變化率）
        dk_max = c.max_lat_jerk / (v_eff * v_eff) * dt
        k = float(np.clip(k, self.k_prev - dk_max, self.k_prev + dk_max))
        self.k_prev = k
        if t_now_s is not None:
            self.lag.record(t_now_s, k)
        g = max(c.gains(v), 1e-4)
        u = -k / g  # 曲率左正 → 搖桿負（左）
        if c.steer_curve:
            u = self.inverse_curve(u)
        # 反向死區補償
        elif c.deadzone > 0.0 and abs(u) > 1e-4:
            u = math.copysign(c.deadzone + (1.0 - c.deadzone) * min(1.0, abs(u)), u)
        u = float(np.clip(u, -c.stick_max, c.stick_max))
        # 搖桿迴轉率限制
        du = c.stick_slew_per_s * dt
        u = float(np.clip(u, self.u_prev - du, self.u_prev + du))
        self.u_prev = u
        if c.dither:
            u = self._sigma_delta(u)
        self.debug.k_target, self.debug.k_cmd, self.debug.gain = k_target, k, g
        return u

    def inverse_curve(self, effect: float) -> float:
        """想要的轉向效果比例（帶正負號）→ 搖桿量，依 steer_curve 反查（線性內插）。"""
        pts = sorted((float(a), float(b)) for a, b in self.cfg.steer_curve)
        sticks = np.array([0.0] + [a for a, _ in pts if a > 0.0])
        effects = np.array([0.0] + [b for a, b in pts if a > 0.0])
        effects = np.maximum.accumulate(effects)  # 保證遞增
        mag = min(abs(effect), float(effects[-1]))
        if mag < 1e-6:
            return 0.0
        # 效果比例為 0 的那段（死區）直接跳過：從「最後一個效果仍為 0 的搖桿量」開始內插
        i0 = int(np.nonzero(effects <= 1e-9)[0][-1])
        u = float(np.interp(mag, effects[i0:], sticks[i0:]))
        return math.copysign(u, effect)

    def _sigma_delta(self, u: float) -> float:
        """一階 sigma-delta：量化到 dither_step，累積誤差回饋，平均值等於原值。"""
        step = self.cfg.dither_step
        target = u + self._dither_acc
        q = round(target / step) * step
        self._dither_acc = target - q
        return float(np.clip(q, -1.0, 1.0))
