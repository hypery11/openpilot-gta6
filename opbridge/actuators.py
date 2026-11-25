"""openpilot 的 carControl.actuators（curvature、accel）→ GTA6 的左搖桿與 R2／L2。

轉向：openpilot 曲率（右轉為正，與 calib 座標 z 朝下一致；方向盤角則是左正）→ 「滿舵比例」= +κ / G(v)
（G = 該車速下滿舵的曲率）→ 依實測的非線性 steer_curve 反查搖桿量（搖桿 + = 右）。
縱向：只做前饋對應（之後換成實測的「扳機 → 加速度」表）；追蹤誤差交給 openpilot 自己的 longcontrol
（Honda 的 kiV 0.5–1.2，對 aEgo 積分），這裡再加回授會重複。兩個扳機互斥；
靜止時 L2 會變倒車 → 車速很低而且 openpilot 要減速時放開 L2（停車狀態）。
不依賴 openpilot，單元測試直接呼叫。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from opgta6.control.lateral import LateralConfig, LateralController


@dataclass
class PedalConfig:
    # GTA 的 R2 比較像「加速度」而不是「油門開度」：實測舊皮卡 R2 0.35 起步就有 3.5–4 m/s²，
    # 超過 openpilot excessiveActuation 的 4 m/s²（整個 session 鎖死）。前饋給小一點，
    # 不足的部分由 openpilot 自己的 longcontrol 積分補（kiV 0.5–1.2）。扳機 → 加速度表量完再換。
    throttle_hold: float = 0.06  # 維持車速需要的 R2（accel ≈ 0、低速）
    # 阻力隨車速增加：夜間實測（2026-11-19）只靠 0.06 + 0.08·a，openpilot 一直要 +2 m/s² 也只能到 15–20 km/h；
    # 夜間 R2 0.22 ≈ 定速 15–20 km/h、fit.py 合併擬合 0.047（R² 低）→ 取 0.035：30 km/h 定速約 0.35、50 km/h 約 0.55
    throttle_per_speed: float = 0.035  # 每 1 m/s 車速多給多少 R2
    throttle_per_accel: float = 0.08  # 每 1 m/s² 加多少 R2
    throttle_max: float = 0.8
    brake_per_decel: float = 0.12  # 每 1 m/s² 減速踩多少 L2
    brake_max: float = 1.0
    coast_band: float = 0.15  # |accel| 小於這個值 → 油門維持、不踩煞車
    stop_speed: float = 0.5  # 低於這個車速、又要減速 → 放開 L2（避免變成倒車）
    engine_brake: float = 1.5  # 放開油門大約就有這麼多減速（m/s²）；比這更強的減速才踩 L2
    # 起步：靜止時前饋只有 0.06 + 0.08·a ≈ 0.15，重皮卡推不動 → 被當成「卡住」觸發倒車（2026-11-19 實測）
    launch_speed: float = 1.5  # 低於這個車速、openpilot 要加速 → 至少給 launch_throttle
    launch_throttle: float = 0.26
    launch_accel: float = 0.3


@dataclass
class ActuatorConfig:
    lateral: LateralConfig = field(default_factory=LateralConfig)
    pedals: PedalConfig = field(default_factory=PedalConfig)
    stick_slew_per_s: float = 3.0  # 搖桿每秒最多變化（滿行程 = 1）
    stick_max: float = 1.0
    # 低速橫向閘門：曲率 = 側向加速度 / v²，低速時模型輸出的小誤差會變成很大的曲率（實測 2–4 m/s 時把車甩上人行道）。
    # 真車的 openpilot 也有 minSteerSpeed。lat_min_speed 以下方向盤回正，往下 lat_blend_mps 內線性過渡。
    lat_min_speed: float = 0.0
    lat_blend_mps: float = 2.0


class ActuatorMapper:
    def __init__(self, cfg: ActuatorConfig | None = None) -> None:
        self.cfg = cfg or ActuatorConfig()
        self.lat = LateralController(self.cfg.lateral)
        self.u_prev = 0.0
        self.gain_scale = 1.0  # 線上校正的增益比例（opbridge/steerid.py GainAdapter；> 1 = 這台車轉得比表上多）

    def reset(self) -> None:
        self.u_prev = 0.0

    def steer(self, curvature: float, v: float, dt: float) -> float:
        """openpilot 曲率（右轉為正，1/m）→ 左搖桿 X（+ = 右）。

        依據：controlsd 的 curvature = −VM.calc_curvature(方向盤角，左正)、latcontrol_pid 用
        get_steer_from_curvature(−desired_curvature)、excessive actuation 檢查把它和 FRD 座標的偏航率（右正）相乘比對。
        """
        g = max(self.cfg.lateral.gains(max(v, 0.0)) * self.gain_scale, 1e-4)
        u = curvature / g
        if self.cfg.lateral.steer_curve:
            u = self.lat.inverse_curve(u)
        u = max(-self.cfg.stick_max, min(self.cfg.stick_max, u))
        if self.cfg.lat_min_speed > 0:
            lo = self.cfg.lat_min_speed - self.cfg.lat_blend_mps
            u *= max(0.0, min(1.0, (v - lo) / max(self.cfg.lat_blend_mps, 1e-3)))
        du = self.cfg.stick_slew_per_s * max(dt, 0.0)
        u = max(self.u_prev - du, min(self.u_prev + du, u))
        self.u_prev = u
        return u

    def pedals(self, accel: float, v: float) -> tuple[float, float]:
        """openpilot 期望加速度（m/s²）→（R2, L2），互斥。

        GTA 放開油門的引擎煞車很強（實測 8 km/h 時約 2 m/s²）：小幅減速（≥ −engine_brake）用「少給油門」，
        不放開也不踩煞車；超過引擎煞車的減速才踩 L2。殘差交給 openpilot longcontrol 的積分。
        """
        p = self.cfg.pedals
        if v < p.stop_speed and accel < p.coast_band:
            return 0.0, 0.0  # 停著、不需要加速：什麼都不踩（靜止踩 L2 = 倒車）
        thr = p.throttle_hold + p.throttle_per_speed * max(v, 0.0) + p.throttle_per_accel * accel
        if v < p.launch_speed and accel > p.launch_accel:
            thr = max(thr, p.launch_throttle)
        if accel >= -p.engine_brake:
            return min(p.throttle_max, max(0.0, thr)), 0.0
        brk = p.brake_per_decel * (-accel - p.engine_brake)
        return 0.0, min(p.brake_max, max(0.0, brk))


# openpilot longitudinalPlan.speeds 的時間點（ModelConstants.T_IDXS[:CONTROL_N]）
T_IDXS = [10.0 * (i / 32) ** 2 for i in range(33)]
CONTROL_T = T_IDXS[:17]


@dataclass
class SpeedTrackConfig:
    lookahead_s: float = 0.5  # 追 openpilot 計畫在多久之後的車速
    # GTA 的車速量測（光流／里程計）有約 0.5–1 s 的延遲與落後：增益太大會來回擺（2026-11-20 夜間實測 sd 9.5 km/h；
    # 加延遲的模擬：kp 0.10／ki 0.06 → 快車 sd 7.0，kp 0.05／ki 0.02／band 1.5 → sd 1.1）
    kp: float = 0.05  # 每 (m/s) 車速誤差多少 R2
    ki: float = 0.02  # 積分：學到「這台車維持車速要多少 R2」
    i_init: float = 0.15
    i_max: float = 0.75
    ff_accel: float = 0.06  # 計畫加速度的前饋（每 m/s²）
    brake_err: float = 0.8  # 比參考車速快超過這麼多（m/s）才踩 L2（GTA 引擎煞車本身就很強）
    ref_band: float = 1.5  # 參考車速最多領先／落後目前車速多少（m/s）
    kp_brake: float = 0.12
    ff_brake: float = 0.08  # 計畫減速的前饋（每 m/s²）
    launch_speed: float = 1.5
    launch_throttle: float = 0.26
    # 起步推不動就逐步加大（2026-11-20 轎車：0.26 推了 1.3 s 才開始動、0.36 才走 → 被當成卡住、觸發倒車）
    launch_ramp_per_s: float = 0.15
    launch_throttle_max: float = 0.45
    stop_speed: float = 0.5
    # 計畫明顯減速（aTarget ≤ coast_accel）就完全放開油門。2026-11-20：路口紅燈模型要 −1.9 m/s²，追蹤器的積分（維持巡航的
    # 油門）讓它在油門 0.43 和煞車 0.2 之間每半秒來回切換，實際只減 1.4 m/s² → 衝進路口、AEB 在橫向來車前煞停。
    # GTA 放開油門本身就有約 engine_brake 的減速；更多的才踩 L2
    coast_accel: float = -0.5
    engine_brake: float = 1.2  # 高速時（舊的固定值；現在用 engine_brake_v／_a 依車速內插）
    # 放開油門的減速依車速（2026-11-20 三趟實測，openpilot 接合、沒踩煞車）：47–65 km/h 約 1.2、32–47 km/h 約 1.0、
    # 18–32 km/h 幾乎 0 → 低速時中等的減速要求（−0.8 ~ −1.2）以前完全沒踩煞車，實際只減 0.2
    engine_brake_v: tuple = (5.0, 8.0, 10.0, 14.0)
    engine_brake_a: tuple = (0.1, 0.4, 0.9, 1.2)
    brake_per_decel: float = 0.12  # 引擎煞車以外，每 1 m/s² 踩多少 L2（同 PedalConfig）


class SpeedTracker:
    """追 openpilot 縱向計畫（aTarget）：把計畫加速度積分成參考車速，再用 PI 追參考車速。

    GTA 每台車的「扳機 → 加速度」差很多（實測同樣 R2 0.45：舊皮卡上不了 20 km/h、雙門車衝到 60），
    前饋表擋不住；PI 的積分自己學這台車維持車速要多少油門。不能直接追「計畫 0.5 s 後的車速」：
    MPC 每個週期都從目前車速重新規劃，那個誤差永遠只有零點幾 m/s（模擬器實測設 50 跑到 61–68 km/h）。
    參考車速 = ∫aTarget，限制在目前車速 ±band 內（避免卡住或撞牆時積分飄走）。
    """

    def __init__(self, cfg: SpeedTrackConfig | None = None, throttle_max: float = 0.8) -> None:
        self.cfg = cfg or SpeedTrackConfig()
        self.throttle_max = throttle_max
        self.i = self.cfg.i_init
        self.e = 0.0
        self.v_ref: float | None = None
        self.launch_s = 0.0  # 起步（低速、要加速）持續多久：油門逐步加大

    def reset(self) -> None:
        self.e = 0.0
        self.v_ref = None  # 積分（這台車的維持油門）保留
        self.launch_s = 0.0

    @property
    def launching(self) -> bool:
        """起步中、油門還沒加到最大：這時車子沒在動不算「卡住」（卡住偵測等加到最大才開始計時）。"""
        c = self.cfg
        return 0.0 < self.launch_s < (c.launch_throttle_max - c.launch_throttle) / max(1e-6, c.launch_ramp_per_s)

    def target(self, speeds: list[float]) -> float:
        import numpy as np

        return float(np.interp(self.cfg.lookahead_s, CONTROL_T[: len(speeds)], speeds))

    def step(self, v_plan: float, a_tgt: float, v: float, dt: float) -> tuple[float, float]:
        """v_plan：計畫車速（只在剛接合時當參考車速起點）；a_tgt：計畫加速度；v：目前車速。"""
        c = self.cfg
        dt = max(0.0, min(0.2, dt))
        if self.v_ref is None:
            self.v_ref = v
        self.v_ref = max(v - c.ref_band, min(v + c.ref_band, self.v_ref + a_tgt * dt))
        v_tgt = self.v_ref
        if v < c.stop_speed and v_tgt < 0.3 and a_tgt <= 0.0:
            self.v_ref = max(0.0, self.v_ref)
            self.launch_s = 0.0
            return 0.0, 0.0  # 停著：什麼都不踩（靜止踩 L2 = 倒車）
        e = v_tgt - v
        self.e = e
        if a_tgt <= c.coast_accel:
            self.launch_s = 0.0  # 積分不動：放開油門是暫時的，維持巡航要的油門照樣記著
            if v < c.stop_speed:
                return 0.0, 0.0
            eb = float(np.interp(v, c.engine_brake_v, c.engine_brake_a))
            brk = c.brake_per_decel * max(0.0, -a_tgt - eb)
            if e < -c.brake_err:
                brk += c.kp_brake * (-e - c.brake_err)
            return 0.0, min(1.0, max(0.0, brk))
        if e < -c.brake_err:
            self.launch_s = 0.0
            self.i = max(0.0, self.i + c.ki * e * dt)
            if v < c.stop_speed:
                return 0.0, 0.0
            brk = c.kp_brake * (-e - c.brake_err) + c.ff_brake * max(0.0, -a_tgt)
            return 0.0, min(1.0, max(0.0, brk))
        thr = self.i + c.kp * e + c.ff_accel * a_tgt
        if not (thr >= self.throttle_max and e > 0):  # 飽和時不再往上積（anti-windup）
            self.i = min(c.i_max, max(0.0, self.i + c.ki * e * dt))
        if v < c.launch_speed and a_tgt > 0.3:
            self.launch_s += dt
            thr = max(thr, min(c.launch_throttle_max, c.launch_throttle + c.launch_ramp_per_s * self.launch_s))
        else:
            self.launch_s = 0.0
        return min(self.throttle_max, max(0.0, thr)), 0.0


def yaw_to_steering_deg(vm, yaw_rate_left: float, v: float, roll: float = 0.0) -> float:
    """觀測到的偏航率（左正）→ 模擬的方向盤角（度，左正），用 openpilot 自己的車輛模型（與 paramsd 一致）。

    VehicleModel 本身是左正（calc_curvature 與方向盤角同號）；controlsd 再取負號變成右正的 curvature。
    """
    if v < 1.0:
        return 0.0
    curv = yaw_rate_left / v
    return math.degrees(vm.get_steer_from_curvature(curv, v, roll))
