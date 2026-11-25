"""縱向控制：目標車速 → R2（油門）／L2（煞車）。

GTA 專屬規則：
  - L2 在接近靜止時會變成倒車 → 車速 < stop_speed 且目標 < 1 m/s 時進入 STOPPED 並放開 L2
  - 兩個扳機互斥，切換前停留 switch_hold_s
  - 起步第一秒 R2 不超過 launch_throttle_max，避免低速打滑
沒有可靠車速估計時（v_est=None）退化為「固定油門＋危險時煞車」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class LongitudinalConfig:
    v_cruise: float = 13.9  # m/s（50 km/h）
    v_max: float = 30.0
    a_lat_max: float = 2.5  # 彎道限速用的側向加速度上限
    accel_max: float = 1.5  # m/s²
    decel_comfort: float = 2.5
    decel_max: float = 7.0
    t_follow: float = 1.45  # 跟車時距 s
    d_stop: float = 6.0  # 停車距離 m
    ttc_brake_s: float = 3.0  # 開始煞車的 TTC
    ttc_emergency_s: float = 1.3
    kp: float = 0.6  # 加速度命令 per (m/s) 速度誤差
    ki: float = 0.08
    i_limit: float = 1.0
    throttle_per_accel: float = 0.22  # 前饋：每 m/s² 需要的 R2（sysid 後覆寫）
    throttle_hold: float = 0.12  # 維持定速所需的基礎油門（克服阻力，sysid 後覆寫）
    brake_per_decel: float = 0.12  # 每 m/s² 需要的 L2
    throttle_max: float = 0.8
    brake_max: float = 1.0
    launch_throttle_max: float = 0.4
    launch_time_s: float = 1.0
    switch_hold_s: float = 0.1
    stop_speed: float = 0.5
    blind_throttle: float = 0.25  # 沒有車速估計時的固定油門


@dataclass
class LongitudinalDebug:
    v_target: float = 0.0
    a_cmd: float = 0.0
    state: str = "idle"
    limiter: str = ""


class LongitudinalController:
    def __init__(self, cfg: LongitudinalConfig | None = None) -> None:
        self.cfg = cfg or LongitudinalConfig()
        self.reset()

    def reset(self) -> None:
        self.i_term = 0.0
        self.pedal = "none"  # 目前踩著的踏板："throttle" | "brake" | "none"
        self.last_pedal = "none"  # 最後一次踩過的踏板
        self.release_t = -1e9  # 最後一次放開踏板的時間
        self.t = 0.0
        self.stopped = True  # 假設從靜止起步
        self.launch_t0: float | None = None
        self.debug = LongitudinalDebug()

    def target_speed(
        self,
        *,
        curvature_ahead: float | None = None,
        lead_ttc_s: float | None = None,
        lead_dist_m: float | None = None,
        v_est: float | None = None,
        perception_limit: float | None = None,
        stop_request: bool = False,
    ) -> tuple[float, str]:
        """取各限制的最小值。回傳（目標車速, 限制來源）。"""
        c = self.cfg
        v_t, why = min(c.v_cruise, c.v_max), "cruise"
        if perception_limit is not None and perception_limit < v_t:
            v_t, why = perception_limit, "perception"
        if curvature_ahead is not None and abs(curvature_ahead) > 1e-4:
            v_curve = math.sqrt(c.a_lat_max / abs(curvature_ahead))
            if v_curve < v_t:
                v_t, why = v_curve, "curve"
        if lead_dist_m is not None and v_est is not None:
            # 期望距離 = d_stop + t_follow·v；距離不足就降速
            gap = lead_dist_m - c.d_stop
            v_gap = max(0.0, gap / c.t_follow)
            if v_gap < v_t:
                v_t, why = v_gap, "lead_gap"
        if lead_ttc_s is not None and lead_ttc_s < c.ttc_brake_s and v_est is not None:
            v_ttc = v_est * max(0.0, (lead_ttc_s - c.ttc_emergency_s) / (c.ttc_brake_s - c.ttc_emergency_s))
            if v_ttc < v_t:
                v_t, why = v_ttc, "lead_ttc"
        if stop_request:
            v_t, why = 0.0, "stop"
        return max(0.0, v_t), why

    def update(
        self,
        dt: float,
        v_est: float | None,
        v_target: float,
        *,
        emergency: bool = False,
        hold_brake: float | None = None,
    ) -> tuple[float, float]:
        """回傳（throttle, brake），兩者 ∈ [0, 1] 且互斥。"""
        c = self.cfg
        self.t += dt
        d = self.debug
        d.v_target = v_target
        if emergency:
            self.i_term = 0.0
            if v_est is not None and v_est < c.stop_speed:
                return self._out(0.0, 0.0, "estop_stopped")
            return self._out(0.0, c.brake_max, "emergency")
        if hold_brake is not None:  # 軟性解除：固定減速度煞停
            self.i_term = 0.0
            if v_est is not None and v_est < c.stop_speed:
                return self._out(0.0, 0.0, "soft_stopped")
            return self._out(0.0, min(c.brake_max, hold_brake * c.brake_per_decel), "soft_brake")
        if v_est is None:
            # 沒有車速：固定小油門；目標為 0 時輕煞
            if v_target < 0.5:
                return self._out(0.0, 0.3, "blind_stop")
            return self._out(min(c.blind_throttle, c.throttle_max), 0.0, "blind")
        # 靜止狀態機：防止 L2 變倒車
        if v_est < c.stop_speed and v_target < 1.0:
            self.stopped = True
            self.i_term = 0.0
            return self._out(0.0, 0.0, "stopped")
        if self.stopped and v_target >= 1.0:
            self.stopped = False
            self.launch_t0 = self.t
        err = v_target - v_est
        self.i_term = max(-c.i_limit, min(c.i_limit, self.i_term + c.ki * err * dt))
        a_cmd = c.kp * err + self.i_term
        a_cmd = max(-c.decel_max, min(c.accel_max, a_cmd))
        d.a_cmd = a_cmd
        if a_cmd >= -0.3:  # 小幅減速靠收油門
            thr = c.throttle_hold * min(1.0, v_target / 10.0) + c.throttle_per_accel * max(0.0, a_cmd)
            if a_cmd < 0:
                thr = max(0.0, thr + c.throttle_per_accel * a_cmd * 2.0)
            lim = c.throttle_max
            if self.launch_t0 is not None and self.t - self.launch_t0 < c.launch_time_s:
                lim = min(lim, c.launch_throttle_max)
            return self._out(min(lim, thr), 0.0, "drive")
        brk = min(c.brake_max, c.brake_per_decel * (-a_cmd))
        return self._out(0.0, brk, "brake")

    def _out(self, thr: float, brk: float, state: str) -> tuple[float, float]:
        """扳機互斥＋「換踏板」時的停留（同一個踏板放開再踩不需停留）。"""
        c = self.cfg
        want = "throttle" if thr > 0.0 else ("brake" if brk > 0.0 else "none")
        if want != "none" and self.last_pedal not in ("none", want):
            if self.pedal != "none":  # 正踩著另一個踏板 → 先放開
                self.pedal = "none"
                self.release_t = self.t
            if self.t - self.release_t < c.switch_hold_s:
                self.debug.state = state + "(hold)"
                return 0.0, 0.0
        if want == "none" and self.pedal != "none":
            self.release_t = self.t
        self.pedal = want
        if want != "none":
            self.last_pedal = want
        self.debug.state = state
        if want == "throttle":
            return thr, 0.0
        if want == "brake":
            return 0.0, brk
        return 0.0, 0.0
