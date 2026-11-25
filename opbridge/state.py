"""遊戲量測（視覺車速、偏航率）→ openpilot 模擬器狀態：車速、IMU、GPS、模擬方向盤角。

openpilot 的座標約定：
  路面（calib）座標與 device 座標都是 x 前、y 右、z 下；device_from_calib = rot_from_euler(rpyCalib)。
  追尾鏡頭往下看 → rpyCalib 俯仰為正（已驗證 +9.3° → 1208 緩衝的地平線 y = 379.5）。
  locationd 把感測器讀值換成 device 座標：device = [-v[2], -v[1], -v[0]]（加速度計與陀螺儀相同）。
  加速度計量的是比力：靜止水平時 device = [0, 0, -9.81]（pose_kf：h = R·[0,0,-g] + a + ω×v + bias）。
不依賴 openpilot，單元測試直接呼叫。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

G = 9.81


def rot_pitch(theta: float) -> np.ndarray:
    """與 openpilot rot_from_euler([0, θ, 0]) 相同（device_from_calib，只有俯仰）。"""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _to_sensor(d: np.ndarray) -> list[float]:
    # locationd：device = [-v2, -v1, -v0] → v = [-d2, -d1, -d0]
    return [float(-d[2]), float(-d[1]), float(-d[0])]


def imu_sensor_vectors(a_long: float, v: float, yaw_rate_left: float, pitch_rad: float) -> tuple[list[float], list[float]]:
    """回傳 (accelerometer.acceleration.v, gyroscope.gyroUncalibrated.v)。

    a_long：縱向加速度（m/s²，前正）；yaw_rate_left：偏航率（rad/s，左轉為正）。
    比力（路面座標，y 右）= [a, −v·r, −g]：左轉時向心加速度朝左；角速度（z 下）= [0, 0, −r]。
    """
    R = rot_pitch(pitch_rad)
    f_road = np.array([a_long, -v * yaw_rate_left, -G])
    w_road = np.array([0.0, 0.0, -yaw_rate_left])
    return _to_sensor(R @ f_road), _to_sensor(R @ w_road)


def gyro_from_camodo(rot_calib, pitch_rad: float) -> tuple[list[float], float]:
    """openpilot 自己的相機里程計角速度（cameraOdometry.rot，calib 座標 rad/s）→（陀螺儀讀值, 偏航率左正）。

    locationd 會拿陀螺儀的 device z 和相機里程計（device_from_calib @ rot）比，差超過 30×std 就丟掉陀螺儀；
    光流量的偏航率和模型的對不起來 → locationdTemporaryError。回送模型自己的旋轉 → 兩者一致。
    """
    w_dev = rot_pitch(pitch_rad) @ np.asarray(rot_calib, dtype=float)
    return _to_sensor(w_dev), -float(rot_calib[2])


class SpeedCrossCheck:
    """光流車速 ↔ 模型相機里程計車速（cameraOdometry.trans[0]）互相檢查。

    兩者尺度不同（黃昏實測 里程計/光流 中位數 0.81、p10–p90 0.59–1.27），所以維護滾動比值；
    光流和「里程計 ÷ 比值」差超過 max(abs_tol, rel_tol·v) → 視為光流離群值，改用里程計換算值。
    """

    def __init__(self, n: int = 200, abs_tol: float = 2.5, rel_tol: float = 0.35, min_v: float = 3.0) -> None:
        self.ratios: deque = deque(maxlen=n)
        self.abs_tol, self.rel_tol, self.min_v = abs_tol, rel_tol, min_v
        self.replaced = 0

    def ratio(self) -> float:
        return float(np.median(self.ratios)) if len(self.ratios) >= 20 else 1.0

    def check(self, v_flow: float | None, v_co: float | None) -> float | None:
        if v_co is None or not math.isfinite(v_co):
            return v_flow
        r = self.ratio()
        v_co_s = max(0.0, v_co) / max(r, 1e-3)
        if v_flow is None:
            return v_co_s if len(self.ratios) >= 20 else None
        if v_flow > self.min_v and v_co > self.min_v * 0.5:
            ok = abs(v_flow - v_co_s) <= max(self.abs_tol, self.rel_tol * v_co_s)
            if ok:
                self.ratios.append(v_co / v_flow)
                return v_flow
            self.replaced += 1
            return v_co_s
        return v_flow


class SpeedFilter:
    """與 opgta6/app/perception.py 相同：中位數去掉單發離群值，再限制變化率（車速不會瞬間跳）。"""

    def __init__(self, median_n: int = 5, max_accel: float = 8.0) -> None:
        self.hist: deque = deque(maxlen=max(1, median_n))
        self.max_accel = max_accel
        self.v: float | None = None
        self.t: float | None = None

    def reset(self) -> None:
        self.hist.clear()
        self.v = self.t = None

    def update(self, v_raw: float, t: float, a_bounds: tuple[float, float] | None = None) -> float:
        """a_bounds = 這段時間物理上可能的加速度範圍（由踏板推得，見 accel_bounds）；None = ±max_accel。"""
        self.hist.append(max(0.0, float(v_raw)))
        vm = float(np.median(self.hist))
        if self.v is None or self.t is None:
            self.v = vm
        else:
            dt = min(0.5, max(1e-3, t - self.t))
            lo, hi = a_bounds if a_bounds is not None else (-self.max_accel, self.max_accel)
            self.v += float(np.clip(vm - self.v, lo * dt, hi * dt))
            self.v = max(0.0, self.v)
        self.t = t
        return self.v


def accel_bounds(thr: float, brk: float) -> tuple[float, float]:
    """自己送出的踏板 → 車子這段時間「可能」的加速度範圍（m/s²）。

    光流／里程計的車速在 GTA 會跳（追尾鏡頭的彈簧臂、沒紋理的路面、旁邊大車）：
    煞車時量到的車速反而上升 → SpeedTracker 煞更大力 → 正回饋（2026-11-20 實測 45 → 80 km/h 的假車速）。
    物理上：踩煞車不可能加速；沒給油頂多下坡滑一點；給油的上限跟油門成正比（R2 0.35 ≈ 3.5–4 m/s²）。
    減速也一樣受踏板限制（2026-11-20 市區低速實測：輕踩 L2 0.13 時光流說 11.7 → 0.8 km/h／0.6 s，
    實際減速只有 ~2.6 m/s²；速度追蹤以為停了就把油門踩到 0.6 → 暴衝 → 又煞 → 每 1–2 s 走走停停）：
      給油時 −2（阻力）、滑行 −3（引擎煞車 1.5 加餘裕）、煞車 −(2.5 + 1.5·L2/0.12)、最多 −9。
    碰撞時真實車速瞬間歸零、估計會晚約 1 s 跟上：估計偏高 → AEB 的 TTC 偏保守，可以接受。"""
    if brk > 0.05:
        return -min(9.0, 2.5 + 1.5 * brk / 0.12), 0.3
    if thr < 0.05:
        return -3.0, 0.8
    return -2.0, min(6.0, 1.0 + 10.0 * thr)


@dataclass
class GameMotion:
    """目前的車輛運動估計（攝影機執行緒寫、主迴圈讀）。"""

    valid: bool = False
    v: float = 0.0  # m/s
    a: float = 0.0  # m/s²（濾波後的 dv/dt）
    yaw_rate: float = 0.0  # rad/s，左正
    t: float = 0.0  # 最後一次更新的時間（秒，單調時鐘）
    heading: float = 0.0  # 積分出來的航向（rad），只給假 GPS 用
    x: float = 0.0
    y: float = 0.0


class MotionEstimator:
    """光流量測 → 濾波後的車速、加速度、偏航率；並積分出平面位置（假 GPS）。"""

    def __init__(self, median_n: int = 5, max_accel: float = 8.0, tau_a: float = 0.6, tau_yaw: float = 0.15,
                 stale_s: float = 0.5, a_limit: float = 3.5) -> None:
        self.speed = SpeedFilter(median_n, max_accel)
        self.tau_a, self.tau_yaw, self.stale_s = tau_a, tau_yaw, stale_s
        # 合成加速度計的縱向值：車速估計的導數以雜訊為主；openpilot 最多要 +2 / −3.5 m/s²，
        # 超過 a_limit 的尖峰當雜訊（否則被 excessiveActuation 的 > 4 m/s² 抓到、整趟鎖死）
        self.a_limit = a_limit
        self.m = GameMotion()
        self._v_prev: float | None = None
        self._t_prev: float | None = None  # _v_prev 的時間（光流失效的影格不算）

    def reset(self) -> None:
        self.speed.reset()
        self.m = GameMotion()
        self._v_prev = self._t_prev = None

    def update(self, t: float, v_raw: float | None, yaw_raw: float | None,
               a_bounds: tuple[float, float] | None = None) -> GameMotion:
        m = self.m
        dt = min(0.5, max(1e-3, t - m.t)) if m.t else 0.05
        if v_raw is not None and math.isfinite(v_raw):
            v = self.speed.update(v_raw, t, a_bounds)
            if self._v_prev is not None and self._t_prev is not None:
                # 用上一個「有效」車速的時間差：中間幾張光流失效時，用單張的 dt 會把加速度放大好幾倍
                dtv = min(0.5, max(1e-3, t - self._t_prev))
                a_inst = (v - self._v_prev) / dtv
                k = dtv / (self.tau_a + dtv)
                m.a += k * (a_inst - m.a)
                m.a = max(-self.a_limit, min(self.a_limit, m.a))
            self._v_prev, self._t_prev = v, t
            m.v = v
            m.valid = True
        if yaw_raw is not None and math.isfinite(yaw_raw):
            k = dt / (self.tau_yaw + dt)
            m.yaw_rate += k * (float(yaw_raw) - m.yaw_rate)
        m.heading += m.yaw_rate * dt
        m.x += m.v * math.cos(m.heading) * dt
        m.y += m.v * math.sin(m.heading) * dt
        m.t = t
        return m

    def stale(self, now: float) -> bool:
        return (not self.m.valid) or (now - self.m.t) > self.stale_s


def lane_heading_deg(xs_list: list, ys_list: list, probs: list, edge_xs: list, edge_ys: list, edge_stds: list,
                     x0: float, span: float = 25.0, min_prob: float = 0.15, max_edge_std: float = 1.0) -> tuple[float | None, str]:
    """openpilot 模型看到的前方車道方向（度，右正），從 x0 到 x0+span 的斜率；回傳（角度, 依據）。

    優先用自車車道兩側線（laneLines[1]、[2]，機率 > min_prob），沒有就用路緣（roadEdges，std < max_edge_std）。
    都沒有 → (None, "none")：模型沒看到可以跟的車道（例如車頭垂直道路、停車場）。
    """
    def slope(xs, ys):
        if len(xs) < 2:
            return None
        y0 = float(np.interp(x0, xs, ys))
        y1 = float(np.interp(x0 + span, xs, ys))
        return math.degrees(math.atan2(y1 - y0, span))

    hs = [slope(xs_list[i], ys_list[i]) for i in (1, 2) if i < len(probs) and probs[i] > min_prob]
    hs = [h for h in hs if h is not None]
    if hs:
        return float(np.median(hs)), "lane"
    hs = [slope(edge_xs[i], edge_ys[i]) for i in range(len(edge_xs)) if i < len(edge_stds) and edge_stds[i] < max_edge_std]
    hs = [h for h in hs if h is not None]
    if hs:
        return float(np.median(hs)), "edge"
    return None, "none"
