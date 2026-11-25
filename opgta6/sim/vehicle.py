"""仿 GTA 的車輛模型（以 GTA V／RAGE 社群重製邏輯為代理，GTA VI 可能不同）。

轉向鏈（research_notes/.../control_and_latency.md 第 1 節）：
    搖桿 X ∈ [-1, 1]（lx/32767，+ = 右）
      → 死區（可選，重新縮放）
      → 一階平滑 τ = 0.22 s
      → 速度衰減 f(v) = 1（v < 3 m/s），否則 min(1, 0.15 + 0.9^(v − 7.2))
      → 輪角 δ = 輸入·f(v)·40°
      → 運動學自行車模型（軸距 2.7 m，參考點 = 後軸中心）：κ = tan(δ)/L
      → 側向加速度上限約 8 m/s²（超過後軟性飽和 = 轉向不足）
縱向：R2 驅動（最大 4 m/s²，功率受限，極速約 45 m/s）、L2 煞車（最大 8 m/s²）、
      停止時持續按 L2 → 倒車（約 2 m/s²，GTA 行為）、倒車中按 R2 = 煞車；空氣阻力 + 滾動阻力。

符號：角度、曲率、輪角皆左正；速度 v 為車身前進方向速度（倒車為負）。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

GEAR_DRIVE = 1
GEAR_REVERSE = -1


@dataclass
class VehicleParams:
    """車輛參數（全部可調；CLI 用 --veh 名稱=值 覆寫）。"""

    # 尺寸
    wheelbase: float = 2.7
    length: float = 4.6
    width: float = 1.9
    height: float = 1.45
    # 轉向鏈
    stick_deadzone: float = 0.0  # 搖桿死區（0..1，死區外重新縮放到 0..1）
    steer_tau_s: float = 0.22  # 輸入一階平滑時間常數
    steer_center_tau_s: float = 0.22  # 搖桿回中（輸入 ≈ 0）時的時間常數
    steer_reduction_v0: float = 3.0  # 低於此速度（m/s）不衰減
    steer_reduction_base: float = 0.15  # f(v) = min(1, base + rate^(v − vref))
    steer_reduction_rate: float = 0.9
    steer_reduction_vref: float = 7.2
    max_steer_deg: float = 40.0  # fSteeringLock
    # 側向
    lat_accel_max: float = 8.0  # 柏油路面側向加速度上限（m/s²）
    lat_accel_knee: float = 0.85  # 需求超過 knee·上限才開始軟性飽和（1.0 = 硬截斷）
    understeer_scrub: float = 0.15  # 轉向不足時，超出的側向需求有多少比例變成縱向減速
    # 縱向
    drive_accel_max: float = 4.0  # R2 全開的最大驅動加速度（低速）
    top_speed: float = 45.0  # R2 全開的平衡速度（由此反推功率）
    brake_decel_max: float = 8.0  # L2 全按的煞車減速度
    reverse_accel_max: float = 2.0  # 倒車加速度
    reverse_top_speed: float = 12.0
    rolling_decel: float = 0.25  # 滾動阻力（m/s²）
    drag_coeff: float = 0.0005  # 空氣阻力 a = c·v²（1/m）
    engine_brake_decel: float = 0.3  # 放開油門時的引擎煞車（m/s²）
    trigger_deadzone: float = 0.0  # 扳機死區（0..1，重新縮放）
    throttle_tau_s: float = 0.10  # 油門反應時間常數
    brake_tau_s: float = 0.05  # 煞車反應時間常數
    trigger_on: float = 0.1  # 視為「按著」扳機的門檻（換檔判斷用）
    stop_speed: float = 0.3  # 低於此速度視為停止（m/s）
    reverse_engage_s: float = 0.25  # 停止後持續按 L2 多久切入倒車
    # 路外（草地／人行道）
    offroad_rolling_decel: float = 1.5
    offroad_lat_accel_max: float = 5.0

    @property
    def rear_to_center(self) -> float:
        """後軸中心到車身幾何中心的距離（假設前後懸相同 → 軸距中點）。"""
        return 0.5 * self.wheelbase

    @property
    def drive_power(self) -> float:
        """比功率（W/kg = m²/s³）：讓 R2 全開時在 top_speed 與阻力平衡。"""
        v = self.top_speed
        return v * (self.rolling_decel + self.drag_coeff * v * v)

    def replace(self, **kw) -> "VehicleParams":
        d = asdict(self)
        d.update(kw)
        return VehicleParams(**d)

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


def apply_deadzone(x: float, dz: float) -> float:
    """死區＋重新縮放：|x| ≤ dz → 0；滿量程仍為 ±1。"""
    if dz <= 0.0:
        return x
    ax = abs(x)
    if ax <= dz:
        return 0.0
    return math.copysign(min(1.0, (ax - dz) / (1.0 - dz)), x)


def speed_reduction(v: float, p: VehicleParams) -> float:
    """GTA 的速度相關轉向衰減 f(v)。v 為前進速度（倒車 < 0 → 1）。"""
    if v < p.steer_reduction_v0:
        return 1.0
    return min(1.0, p.steer_reduction_base + p.steer_reduction_rate ** (v - p.steer_reduction_vref))


def soft_limit(x: float, lim: float, knee: float) -> float:
    """C1 連續的軟性飽和：|x| ≤ knee·lim 時原值，之後以 tanh 漸近 lim。"""
    ax = abs(x)
    k = knee * lim
    if ax <= k:
        return x
    if knee >= 1.0:
        return math.copysign(lim, x)
    span = lim - k
    return math.copysign(k + span * math.tanh((ax - k) / span), x)


def wheel_angle(stick: float, v: float, p: VehicleParams) -> float:
    """穩態輪角（rad，左正）：平滑已收斂時，搖桿 stick（+ = 右）在速度 v 的輪角。"""
    return -apply_deadzone(stick, p.stick_deadzone) * speed_reduction(v, p) * math.radians(p.max_steer_deg)


def steady_state_curvature(stick: float, v: float, p: VehicleParams, offroad: bool = False) -> float:
    """穩態行駛曲率（1/m，左正）＝控制層要辨識的 G(v)·u（含側向上限）。

    小角度時 κ ≈ −stick·f(v)·δmax/L；|v²κ| 超過上限時軟性飽和到 lat_accel_max/v²。
    """
    kappa = math.tan(wheel_angle(stick, v, p)) / p.wheelbase
    return limit_curvature(kappa, v, p, offroad)[0]


def limit_curvature(kappa_cmd: float, v: float, p: VehicleParams, offroad: bool = False) -> tuple[float, float]:
    """套用側向加速度上限。回傳（實際曲率, 超出的側向需求 m/s²）。"""
    v2 = v * v
    if v2 < 1e-6:
        return kappa_cmd, 0.0
    lim = p.offroad_lat_accel_max if offroad else p.lat_accel_max
    a_cmd = v2 * kappa_cmd
    a_eff = soft_limit(a_cmd, lim, p.lat_accel_knee)
    return a_eff / v2, abs(a_cmd) - abs(a_eff)


@dataclass
class VehicleState:
    """車輛狀態。x, y 為後軸中心（世界座標），psi 為車身航向。"""

    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    v: float = 0.0  # 前進速度（m/s，倒車為負）
    steer: float = 0.0  # 平滑後的搖桿值（-1..1，+ = 右）
    r2: float = 0.0  # 平滑後的油門（0..1）
    l2: float = 0.0  # 平滑後的煞車（0..1）
    gear: int = GEAR_DRIVE
    rev_timer: float = 0.0
    # 上一步的衍生量（真值輸出用）
    delta: float = 0.0  # 輪角（rad，左正）
    kappa: float = 0.0  # 實際行駛曲率（1/m，左正）
    yaw_rate: float = 0.0  # rad/s
    a_long: float = 0.0  # 縱向加速度 m/s²
    a_lat: float = 0.0  # 側向加速度 m/s²（左正）
    understeer: float = 0.0  # 超出的側向需求 m/s²
    braking: bool = False  # 煞車燈


class Vehicle:
    """單一車輛的時間積分（決定性，與實際時間無關）。"""

    def __init__(self, params: VehicleParams | None = None, state: VehicleState | None = None) -> None:
        self.p = params or VehicleParams()
        self.s = state or VehicleState()

    # ---- 座標 ----
    def center(self) -> tuple[float, float]:
        """車身幾何中心（世界座標）。"""
        c = self.p.rear_to_center
        return self.s.x + c * math.cos(self.s.psi), self.s.y + c * math.sin(self.s.psi)

    def set_center_pose(self, x: float, y: float, psi: float, v: float = 0.0) -> None:
        """以車身中心設定位置（重設車況）。"""
        c = self.p.rear_to_center
        self.s = VehicleState(x=x - c * math.cos(psi), y=y - c * math.sin(psi), psi=psi, v=v)

    # ---- 積分 ----
    def step(self, dt: float, stick: float, r2: float, l2: float, offroad: bool = False) -> None:
        """前進 dt 秒。stick ∈ [-1, 1]（+ = 右）、r2/l2 ∈ [0, 1]（已是遊戲實際收到的值）。"""
        p, s = self.p, self.s
        stick = max(-1.0, min(1.0, stick))
        r2 = apply_deadzone(max(0.0, min(1.0, r2)), p.trigger_deadzone)
        l2 = apply_deadzone(max(0.0, min(1.0, l2)), p.trigger_deadzone)

        # ---- 轉向：死區 → 一階平滑 → 速度衰減 → 輪角 ----
        u = apply_deadzone(stick, p.stick_deadzone)
        tau = p.steer_tau_s if abs(u) > 1e-3 else p.steer_center_tau_s
        s.steer += (u - s.steer) * (1.0 - math.exp(-dt / tau)) if tau > 0 else (u - s.steer)
        s.delta = -s.steer * speed_reduction(s.v, p) * math.radians(p.max_steer_deg)
        kappa_cmd = math.tan(s.delta) / p.wheelbase

        # ---- 縱向 ----
        s.r2 += (r2 - s.r2) * (1.0 - math.exp(-dt / p.throttle_tau_s)) if p.throttle_tau_s > 0 else (r2 - s.r2)
        s.l2 += (l2 - s.l2) * (1.0 - math.exp(-dt / p.brake_tau_s)) if p.brake_tau_s > 0 else (l2 - s.l2)
        v0 = s.v
        stopped = abs(v0) < p.stop_speed
        if s.gear == GEAR_DRIVE:
            if v0 > 0.0:
                drive = s.r2 * min(p.drive_accel_max, p.drive_power / max(v0, 1e-3))
            else:
                drive = s.r2 * p.drive_accel_max
            brake = s.l2 * p.brake_decel_max
            engine_brake = p.engine_brake_decel if (s.r2 < 0.05 and v0 > 1.0) else 0.0
            if stopped and l2 > p.trigger_on and r2 < p.trigger_on:
                s.rev_timer += dt
                if s.rev_timer >= p.reverse_engage_s:
                    s.gear, s.rev_timer = GEAR_REVERSE, 0.0
            else:
                s.rev_timer = 0.0
        else:
            back = max(0.0, -v0)
            drive = -s.l2 * p.reverse_accel_max * max(0.0, 1.0 - back / p.reverse_top_speed)
            brake = s.r2 * p.brake_decel_max
            engine_brake = p.engine_brake_decel if (s.l2 < 0.05 and back > 1.0) else 0.0
            if stopped and r2 > p.trigger_on and l2 < p.trigger_on:
                s.gear, s.rev_timer = GEAR_DRIVE, 0.0

        kappa, excess = limit_curvature(kappa_cmd, v0, p, offroad)
        roll = p.offroad_rolling_decel if offroad else p.rolling_decel
        resist = roll + p.drag_coeff * v0 * v0 + engine_brake + p.understeer_scrub * excess
        v1 = v0 + drive * dt
        fr = (brake + resist) * dt  # 摩擦類力：只會讓速度趨向 0，不會反向
        if v1 > 0.0:
            v1 = max(0.0, v1 - fr)
        elif v1 < 0.0:
            v1 = min(0.0, v1 + fr)
        s.braking = brake > 0.5 or (s.gear == GEAR_REVERSE and s.r2 > 0.1)

        # ---- 位置（後軸沿圓弧精確積分）----
        vm = 0.5 * (v0 + v1)
        kappa, excess = limit_curvature(kappa_cmd, vm, p, offroad)
        ds = vm * dt
        psi0 = s.psi
        if abs(kappa) > 1e-9:
            psi1 = psi0 + kappa * ds
            s.x += (math.sin(psi1) - math.sin(psi0)) / kappa
            s.y -= (math.cos(psi1) - math.cos(psi0)) / kappa
        else:
            psi1 = psi0
            s.x += ds * math.cos(psi0)
            s.y += ds * math.sin(psi0)
        s.psi = (psi1 + math.pi) % (2.0 * math.pi) - math.pi
        s.v = v1
        s.kappa = kappa
        s.yaw_rate = kappa * vm
        s.a_long = (v1 - v0) / dt
        s.a_lat = vm * vm * kappa
        s.understeer = excess
