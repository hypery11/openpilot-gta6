"""GTA-like vehicle model (using community re-creations of GTA V / RAGE logic as a proxy; GTA VI may differ).

Steering chain (research_notes/.../control_and_latency.md, section 1):
    stick X ∈ [-1, 1] (lx/32767, + = right)
      → deadzone (optional, rescaled)
      → first-order smoothing τ = 0.22 s
      → speed reduction f(v) = 1 (v < 3 m/s), else min(1, 0.15 + 0.9^(v − 7.2))
      → wheel angle δ = input·f(v)·40°
      → kinematic bicycle model (wheelbase 2.7 m, reference point = rear axle center): κ = tan(δ)/L
      → lateral acceleration cap about 8 m/s² (soft saturation beyond it = understeer)
Longitudinal: R2 drive (max 4 m/s², power-limited, top speed about 45 m/s), L2 brake (max 8 m/s²),
      holding L2 while stopped → reverse (about 2 m/s², GTA behavior), R2 while reversing = brake; air drag + rolling resistance.

Signs: angles, curvature and wheel angle are all left positive; speed v is along the body's forward direction (negative when reversing).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

GEAR_DRIVE = 1
GEAR_REVERSE = -1


@dataclass
class VehicleParams:
    """Vehicle parameters (all tunable; override from the CLI with --veh NAME=VALUE)."""

    # Dimensions
    wheelbase: float = 2.7
    length: float = 4.6
    width: float = 1.9
    height: float = 1.45
    # Steering chain
    stick_deadzone: float = 0.0  # stick deadzone (0..1, rescaled to 0..1 outside the deadzone)
    steer_tau_s: float = 0.22  # input first-order smoothing time constant
    steer_center_tau_s: float = 0.22  # time constant when the stick returns to center (input ≈ 0)
    steer_reduction_v0: float = 3.0  # no reduction below this speed (m/s)
    steer_reduction_base: float = 0.15  # f(v) = min(1, base + rate^(v − vref))
    steer_reduction_rate: float = 0.9
    steer_reduction_vref: float = 7.2
    max_steer_deg: float = 40.0  # fSteeringLock
    # Lateral
    lat_accel_max: float = 8.0  # lateral acceleration cap on asphalt (m/s²)
    lat_accel_knee: float = 0.85  # soft saturation starts when demand exceeds knee·cap (1.0 = hard clip)
    understeer_scrub: float = 0.15  # fraction of excess lateral demand that becomes longitudinal deceleration when understeering
    # Longitudinal
    drive_accel_max: float = 4.0  # max drive acceleration at full R2 (low speed)
    top_speed: float = 45.0  # equilibrium speed at full R2 (power is derived from it)
    brake_decel_max: float = 8.0  # braking deceleration at full L2
    reverse_accel_max: float = 2.0  # reverse acceleration
    reverse_top_speed: float = 12.0
    rolling_decel: float = 0.25  # rolling resistance (m/s²)
    drag_coeff: float = 0.0005  # air drag a = c·v² (1/m)
    engine_brake_decel: float = 0.3  # engine braking when off the throttle (m/s²)
    # With R2 released, or any L2 past its dead zone, the game brakes by itself at low speed (2026-12-30, '97: 4.5 m/s² below 2 m/s, 3.6 at
    # 4, 2.4 at 6, 1.2 from 9 on): release_brake x this share on top of the above, unless L2 gives more. With R2 just pressed the car
    # slows down only to creep_speed and goes on at that
    release_brake: float = 3.9
    release_brake_v: tuple = (2.0, 4.0, 6.0, 9.0)
    release_brake_share: tuple = (1.0, 0.77, 0.46, 0.15)
    creep_speed: float = 2.7
    trigger_deadzone: float = 0.0  # trigger deadzone (0..1, rescaled)
    throttle_tau_s: float = 0.10  # throttle response time constant
    brake_tau_s: float = 0.05  # brake response time constant
    trigger_on: float = 0.1  # threshold for a trigger counting as "pressed" (for gear decisions)
    stop_speed: float = 0.3  # below this speed counts as stopped (m/s)
    reverse_engage_s: float = 0.25  # how long L2 must be held after stopping to switch into reverse
    # Off road (grass / sidewalk)
    offroad_rolling_decel: float = 1.5
    offroad_lat_accel_max: float = 5.0

    @property
    def rear_to_center(self) -> float:
        """Distance from the rear axle center to the body's geometric center (assumes equal overhangs -> wheelbase midpoint)."""
        return 0.5 * self.wheelbase

    @property
    def drive_power(self) -> float:
        """Specific power (W/kg = m²/s³): balances drag at top_speed with full R2."""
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
    """Deadzone + rescale: |x| ≤ dz → 0; full scale stays ±1."""
    if dz <= 0.0:
        return x
    ax = abs(x)
    if ax <= dz:
        return 0.0
    return math.copysign(min(1.0, (ax - dz) / (1.0 - dz)), x)


def speed_reduction(v: float, p: VehicleParams) -> float:
    """GTA's speed-dependent steering reduction f(v). v is forward speed (reversing < 0 → 1)."""
    if v < p.steer_reduction_v0:
        return 1.0
    return min(1.0, p.steer_reduction_base + p.steer_reduction_rate ** (v - p.steer_reduction_vref))


def soft_limit(x: float, lim: float, knee: float) -> float:
    """C1-continuous soft saturation: unchanged for |x| ≤ knee·lim, then approaches lim via tanh."""
    ax = abs(x)
    k = knee * lim
    if ax <= k:
        return x
    if knee >= 1.0:
        return math.copysign(lim, x)
    span = lim - k
    return math.copysign(k + span * math.tanh((ax - k) / span), x)


def wheel_angle(stick: float, v: float, p: VehicleParams) -> float:
    """Steady-state wheel angle (rad, left positive): wheel angle for stick (+ = right) at speed v once smoothing has converged."""
    return -apply_deadzone(stick, p.stick_deadzone) * speed_reduction(v, p) * math.radians(p.max_steer_deg)


def steady_state_curvature(stick: float, v: float, p: VehicleParams, offroad: bool = False) -> float:
    """Steady-state path curvature (1/m, left positive) = the G(v)·u the control layer must identify (with the lateral cap).

    For small angles κ ≈ −stick·f(v)·δmax/L; when |v²κ| exceeds the cap it soft-saturates to lat_accel_max/v².
    """
    kappa = math.tan(wheel_angle(stick, v, p)) / p.wheelbase
    return limit_curvature(kappa, v, p, offroad)[0]


def limit_curvature(kappa_cmd: float, v: float, p: VehicleParams, offroad: bool = False) -> tuple[float, float]:
    """Apply the lateral acceleration cap. Returns (actual curvature, excess lateral demand m/s²)."""
    v2 = v * v
    if v2 < 1e-6:
        return kappa_cmd, 0.0
    lim = p.offroad_lat_accel_max if offroad else p.lat_accel_max
    a_cmd = v2 * kappa_cmd
    a_eff = soft_limit(a_cmd, lim, p.lat_accel_knee)
    return a_eff / v2, abs(a_cmd) - abs(a_eff)


@dataclass
class VehicleState:
    """Vehicle state. x, y are the rear axle center (world coordinates), psi the body heading."""

    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    v: float = 0.0  # forward speed (m/s, negative when reversing)
    steer: float = 0.0  # smoothed stick value (-1..1, + = right)
    r2: float = 0.0  # smoothed throttle (0..1)
    l2: float = 0.0  # smoothed brake (0..1)
    gear: int = GEAR_DRIVE
    rev_timer: float = 0.0
    # Derived values from the last step (for ground-truth output)
    delta: float = 0.0  # wheel angle (rad, left positive)
    kappa: float = 0.0  # actual path curvature (1/m, left positive)
    yaw_rate: float = 0.0  # rad/s
    a_long: float = 0.0  # longitudinal acceleration m/s²
    a_lat: float = 0.0  # lateral acceleration m/s² (left positive)
    understeer: float = 0.0  # excess lateral demand m/s²
    braking: bool = False  # brake lights


class Vehicle:
    """Time integration of a single vehicle (deterministic, independent of wall-clock time)."""

    def __init__(self, params: VehicleParams | None = None, state: VehicleState | None = None) -> None:
        self.p = params or VehicleParams()
        self.s = state or VehicleState()

    # ---- coordinates ----
    def center(self) -> tuple[float, float]:
        """Body geometric center (world coordinates)."""
        c = self.p.rear_to_center
        return self.s.x + c * math.cos(self.s.psi), self.s.y + c * math.sin(self.s.psi)

    def set_center_pose(self, x: float, y: float, psi: float, v: float = 0.0) -> None:
        """Set the position by body center (resets the vehicle state)."""
        c = self.p.rear_to_center
        self.s = VehicleState(x=x - c * math.cos(psi), y=y - c * math.sin(psi), psi=psi, v=v)

    # ---- integration ----
    def step(self, dt: float, stick: float, r2: float, l2: float, offroad: bool = False) -> None:
        """Advance dt seconds. stick ∈ [-1, 1] (+ = right), r2/l2 ∈ [0, 1] (already the values the game actually receives)."""
        p, s = self.p, self.s
        stick = max(-1.0, min(1.0, stick))
        r2 = apply_deadzone(max(0.0, min(1.0, r2)), p.trigger_deadzone)
        l2 = apply_deadzone(max(0.0, min(1.0, l2)), p.trigger_deadzone)

        # ---- steering: deadzone → first-order smoothing → speed reduction → wheel angle ----
        u = apply_deadzone(stick, p.stick_deadzone)
        tau = p.steer_tau_s if abs(u) > 1e-3 else p.steer_center_tau_s
        s.steer += (u - s.steer) * (1.0 - math.exp(-dt / tau)) if tau > 0 else (u - s.steer)
        s.delta = -s.steer * speed_reduction(s.v, p) * math.radians(p.max_steer_deg)
        kappa_cmd = math.tan(s.delta) / p.wheelbase

        # ---- longitudinal ----
        s.r2 += (r2 - s.r2) * (1.0 - math.exp(-dt / p.throttle_tau_s)) if p.throttle_tau_s > 0 else (r2 - s.r2)
        s.l2 += (l2 - s.l2) * (1.0 - math.exp(-dt / p.brake_tau_s)) if p.brake_tau_s > 0 else (l2 - s.l2)
        v0 = s.v
        stopped = abs(v0) < p.stop_speed
        if s.gear == GEAR_DRIVE:
            if v0 > 0.0:
                drive = s.r2 * min(p.drive_accel_max, p.drive_power / max(v0, 1e-3))
            else:
                drive = s.r2 * p.drive_accel_max
            brake = s.l2 * p.brake_decel_max if s.l2 > 0.025 else 0.0  # a dead zone
            engine_brake = p.engine_brake_decel if (s.r2 < 0.05 and v0 > 1.0) else 0.0
            if p.release_brake > 0.0:
                if s.r2 < 0.02 or s.l2 > 0.025:
                    own = p.release_brake * float(np.interp(v0, p.release_brake_v, p.release_brake_share))
                    engine_brake += max(0.0, own - brake)
                elif 0.5 < v0 < p.creep_speed:
                    drive = max(drive, engine_brake + p.rolling_decel + p.drag_coeff * v0 * v0)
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
        fr = (brake + resist) * dt  # friction-type forces: only drive speed toward 0, never reverse it
        if v1 > 0.0:
            v1 = max(0.0, v1 - fr)
        elif v1 < 0.0:
            v1 = min(0.0, v1 + fr)
        s.braking = brake > 0.5 or (s.gear == GEAR_REVERSE and s.r2 > 0.1)

        # ---- position (exact rear-axle integration along the arc) ----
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
