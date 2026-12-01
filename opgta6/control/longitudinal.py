"""Longitudinal control: target speed -> R2 (throttle) / L2 (brake).

GTA-specific rules:
  - Near standstill L2 turns into reverse -> when speed < stop_speed and target < 1 m/s, enter STOPPED and release L2
  - The two triggers are mutually exclusive; hold switch_hold_s before switching
  - During the first second of a launch R2 stays at or below launch_throttle_max, to avoid wheelspin at low speed
Without a reliable speed estimate (v_est=None) it falls back to "fixed throttle + brake on danger".
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class LongitudinalConfig:
    v_cruise: float = 13.9  # m/s（50 km/h）
    v_max: float = 30.0
    a_lat_max: float = 2.5  # lateral acceleration cap used for curve speed limits
    accel_max: float = 1.5  # m/s²
    decel_comfort: float = 2.5
    decel_max: float = 7.0
    t_follow: float = 1.45  # following time gap, s
    d_stop: float = 6.0  # stopping distance, m
    ttc_brake_s: float = 3.0  # TTC at which braking starts
    ttc_emergency_s: float = 1.3
    kp: float = 0.6  # acceleration command per (m/s) of speed error
    ki: float = 0.08
    i_limit: float = 1.0
    throttle_per_accel: float = 0.22  # feedforward: R2 needed per m/s² (overridden after sysid)
    throttle_hold: float = 0.12  # base throttle to hold a steady speed (overcomes drag; overridden after sysid)
    brake_per_decel: float = 0.12  # L2 needed per m/s²
    throttle_max: float = 0.8
    brake_max: float = 1.0
    launch_throttle_max: float = 0.4
    launch_time_s: float = 1.0
    switch_hold_s: float = 0.1
    stop_speed: float = 0.5
    blind_throttle: float = 0.25  # fixed throttle when there is no speed estimate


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
        self.pedal = "none"  # pedal currently pressed: "throttle" | "brake" | "none"
        self.last_pedal = "none"  # last pedal pressed
        self.release_t = -1e9  # time the pedal was last released
        self.t = 0.0
        self.stopped = True  # assume we start from standstill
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
        """Take the minimum over all limits. Returns (target speed, limiting source)."""
        c = self.cfg
        v_t, why = min(c.v_cruise, c.v_max), "cruise"
        if perception_limit is not None and perception_limit < v_t:
            v_t, why = perception_limit, "perception"
        if curvature_ahead is not None and abs(curvature_ahead) > 1e-4:
            v_curve = math.sqrt(c.a_lat_max / abs(curvature_ahead))
            if v_curve < v_t:
                v_t, why = v_curve, "curve"
        if lead_dist_m is not None and v_est is not None:
            # desired gap = d_stop + t_follow·v; slow down if the gap is short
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
        """Returns (throttle, brake), both in [0, 1] and mutually exclusive."""
        c = self.cfg
        self.t += dt
        d = self.debug
        d.v_target = v_target
        if emergency:
            self.i_term = 0.0
            if v_est is not None and v_est < c.stop_speed:
                return self._out(0.0, 0.0, "estop_stopped")
            return self._out(0.0, c.brake_max, "emergency")
        if hold_brake is not None:  # soft disengage: brake to a stop at a fixed deceleration
            self.i_term = 0.0
            if v_est is not None and v_est < c.stop_speed:
                return self._out(0.0, 0.0, "soft_stopped")
            return self._out(0.0, min(c.brake_max, hold_brake * c.brake_per_decel), "soft_brake")
        if v_est is None:
            # no speed: small fixed throttle; light brake when the target is 0
            if v_target < 0.5:
                return self._out(0.0, 0.3, "blind_stop")
            return self._out(min(c.blind_throttle, c.throttle_max), 0.0, "blind")
        # standstill state machine: keeps L2 from becoming reverse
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
        if a_cmd >= -0.3:  # small decelerations come from lifting off the throttle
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
        """Trigger mutual exclusion + hold when switching pedals (releasing and re-pressing the same pedal needs no hold)."""
        c = self.cfg
        want = "throttle" if thr > 0.0 else ("brake" if brk > 0.0 else "none")
        if want != "none" and self.last_pedal not in ("none", want):
            if self.pedal != "none":  # another pedal is pressed -> release it first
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
