"""openpilot carControl.actuators (curvature, accel) → GTA6 left stick and R2/L2.

Steering: openpilot curvature (right turn positive, matching the calib frame's z-down; steering angle is left positive) →
"lock fraction" = +κ / G(v) (G = full-lock curvature at this speed) → stick value looked up from the measured nonlinear
steer_curve (stick + = right).
Longitudinal: feedforward mapping only (to be replaced by a measured "trigger → acceleration" table); tracking error is left
to openpilot's own longcontrol (Honda kiV 0.5–1.2, integrating aEgo), so adding feedback here would double it. The two
triggers are mutually exclusive; at standstill L2 becomes reverse → release L2 when speed is very low and openpilot wants
to slow down (stopped state).
No openpilot dependency; unit tests call it directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from opgta6.control.lateral import LateralConfig, LateralController


# What the pedals do when slowing down, measured in the game (2026-12-30: '97 on asphalt, D401-D407, 26 pulses on an airstrip, 145 moments
# of D300-D400 with the true speed). A lifted pickup, 9 pulses on the same strip, does the same: it stops by itself within 15 % of the
# table, L2 0.02 does nothing, 0.03 to 0.10 all stop it alike; only its creeping is slower, 5.7 km/h.
# R2 at ROLL_THROTTLE and no L2: the car rolls, m/s -> m/s², down to 9.8 km/h (2.7 m/s), and creeps on at that speed for ever.
ROLL_THROTTLE = 0.03
ROLL_DECEL_V = (2.7, 3.5, 8.0, 10.0, 14.0)
ROLL_DECEL_A = (0.0, 0.7, 0.7, 0.9, 1.2)
# R2 released: the game brakes by itself, the harder the slower; from creeping the car stands within 0.4 s. Any L2 that works at all does the same
SELF_STOP_V = (2.0, 4.0, 6.0, 9.0)
SELF_STOP_A = (4.5, 3.6, 2.4, 1.2)
# L2: BRAKE_START + BRAKE_GAIN x L2 in total where that is more than the above; nothing at all up to 0.02
BRAKE_START = 1.5
BRAKE_GAIN = 11.0
BRAKE_LEAST = 0.03


def roll_decel(v: float) -> float:
    """Deceleration (m/s²) of a car rolling at v (m/s) with R2 at ROLL_THROTTLE and no L2."""
    return float(np.interp(v, ROLL_DECEL_V, ROLL_DECEL_A))


def self_stop(v: float) -> float:
    """Deceleration (m/s²) at v (m/s) with R2 released and no L2."""
    return float(np.interp(v, SELF_STOP_V, SELF_STOP_A))


# Between rolling and the self-stop the game has nothing for pedals that are held, and it only looks at R2 minus L2 (R2 0.30 with
# L2 0.27 rolls like R2 0.03, 0.20 with 0.20 stops like nothing pressed). Pumping gives everything in between: each time everything
# is released for RELEASE_S the car loses about 0.5 m/s ('97, 2026-12-30, 0 to 25 km/h: every 0.7 s 0.2 to 0.7 m/s², every 0.5 s
# 1.0 to 1.6, every 0.3 s 2.4 to 2.7, every 0.2 s 3.7). Releasing for 0.05 s does nothing while the car creeps.
RELEASE_S = 0.10
PUMP_GAP = 1.2  # m/s²: pump only where rolling and the lightest braking are further apart than this (below about 27 km/h)


def least_braking(v: float) -> float:
    """Deceleration (m/s²) at v (m/s) of the lightest braking the game has for pedals that are held."""
    return max(self_stop(v), BRAKE_START + BRAKE_GAIN * BRAKE_LEAST)


class Brake:
    """(R2, L2) for a deceleration (m/s², positive) at v (m/s), called again and again: what the game cannot do with held pedals
    is made of short releases, as many as it takes to be right on average."""

    def __init__(self) -> None:
        self.owed = 0.0  # m/s the car should have lost by now and has not
        self.release_s = 0.0  # this much of the present release is left

    def reset(self) -> None:
        self.owed = self.release_s = 0.0

    def step(self, decel: float, v: float, dt: float) -> tuple[float, float]:
        least, roll = least_braking(v), roll_decel(v)
        if decel >= least:
            self.reset()
            return ROLL_THROTTLE, min(1.0, (decel - BRAKE_START) / BRAKE_GAIN)
        # the released throttle rather than L2 where they do the same: L2 held a moment too long is reverse
        lightest = (0.0, 0.0) if self_stop(v) >= least else (ROLL_THROTTLE, BRAKE_LEAST)
        if least - roll < PUMP_GAP:
            self.reset()
            return lightest if decel > 0.5 * (roll + least) else (ROLL_THROTTLE, 0.0)
        pulse = (least - roll) * RELEASE_S
        if self.release_s <= 1e-6 and self.owed >= 0.5 * pulse:
            self.release_s = RELEASE_S
        if self.release_s > 1e-6:
            self.release_s -= dt
            self.owed += (decel - least) * dt
            return lightest
        self.owed = max(-0.5 * pulse, min(2.0 * pulse, self.owed + (decel - roll) * dt))
        return ROLL_THROTTLE, 0.0


@dataclass
class PedalConfig:
    # GTA's R2 behaves more like "acceleration" than "throttle position": measured on an old pickup, R2 0.35 gives
    # 3.5–4 m/s² from standstill, above openpilot's excessiveActuation limit of 4 m/s² (locks the whole session). Keep the
    # feedforward small and let openpilot's own longcontrol integrator make up the rest (kiV 0.5–1.2). Replace once the
    # trigger → acceleration table is measured.
    throttle_hold: float = 0.06  # R2 needed to hold speed (accel ≈ 0, low speed)
    # Drag grows with speed: measured at night (2026-11-19), with only 0.06 + 0.08·a openpilot kept asking for +2 m/s² and
    # still only reached 15–20 km/h; at night R2 0.22 ≈ steady 15–20 km/h, the fit.py pooled fit gave 0.047 (low R²) → use
    # 0.035: steady 30 km/h ≈ 0.35, 50 km/h ≈ 0.55
    throttle_per_speed: float = 0.035  # extra R2 per 1 m/s of speed
    throttle_per_accel: float = 0.08  # extra R2 per 1 m/s²
    throttle_max: float = 0.8
    brake_max: float = 1.0
    coast_band: float = 0.15  # |accel| below this → hold throttle, no brake
    stop_speed: float = 0.5  # below this speed and asked to slow down → release L2 (otherwise it becomes reverse)
    # Launch: at standstill the feedforward is only 0.06 + 0.08·a ≈ 0.15, too little to
    # move a heavy pickup → taken for "stuck" and triggers reverse (measured 2026-11-19)
    launch_speed: float = 1.5  # below this speed with openpilot asking to accelerate → at least launch_throttle
    launch_throttle: float = 0.26
    launch_accel: float = 0.3


def anti_deadzone(u: float, dz: float) -> float:
    """Stick value for a game that ignores the inner dz of the travel: +/-(dz + |u| * (1 - dz)).

    GTA6's default left-stick deadzone (setting 4, about a quarter of the travel) swallows openpilot's small
    lane-keeping corrections; the car only turns once the error is large and then drifts back and forth
    (2026-11-27: lane RMS 0.62 m vs 0.37-0.42 m with the deadzone at 0). Players keep the deadzone (worn controllers
    drift), so opbridge maps its command just past it (--game-deadzone; 2026-11-28 in a car with setting 4: stick
    0.2 gave no yaw at all, 0.3 a little, 0.45 clearly). u is in "deadzone 0" units, so the calibrated steering
    curves stay valid. Zero stays zero; the slew limit runs before this, on u.
    """
    if dz <= 0.0 or abs(u) < 1e-4:
        return u
    return math.copysign(dz + (1.0 - dz) * min(1.0, abs(u)), u)


@dataclass
class ActuatorConfig:
    lateral: LateralConfig = field(default_factory=LateralConfig)
    pedals: PedalConfig = field(default_factory=PedalConfig)
    stick_slew_per_s: float = 3.0  # max stick change per second (full travel = 1)
    stick_max: float = 1.0
    # Low-speed lateral gate: curvature = lateral acceleration / v², so at low speed small model errors become huge
    # curvature (2026-11-19, old model and steering table: at 2–4 m/s it flung the car onto the sidewalk). openpilot on real
    # cars has minSteerSpeed too.
    # Below lat_min_speed the wheel returns to centre, with a linear blend over lat_blend_mps below that.
    lat_min_speed: float = 0.0
    lat_blend_mps: float = 2.0
    # Multiply openpilot's requested curvature by this before converting to stick (--steer-boost, default 1). On 2026-11-27
    # the car turned only 0.1–0.3× the request because the new console's in-game left-stick deadzone was at its default of 4
    # (small stick inputs were swallowed); setting it back to 0 fixed it, no boost needed. Kept for experiments
    steer_boost: float = 1.0
    # Lane keeping only: the car already reacts this much below --game-deadzone (0.24), i.e. from stick 0.220 on.
    # 2026-12-20, 17 drives with two cars, command and yaw rate compared with one drive left out each time: past 0.240 the
    # effect did not start from zero, so small requests turned 1.3-1.4x and, once the learned gain had averaged that out,
    # bends only 0.7-0.8x: weaving on straights and running wide onto the line in bends. That gave 0.231, but those drives never
    # sent less than 0.240, so it was an extrapolation. With 0.231 in use (D53-D55, 640 s) small requests still turned 1.7-1.9x;
    # sent stick against yaw rate: best edge 0.224-0.226 whichever drive is left out, unexplained 0.114 instead of 0.15. D56 with
    # 0.226: small 1.5x; D57 with 0.224: small 1.6x, middle 1.06x; with those two drives 0.218-0.222. D58 with
    # 0.222: small 1.5x, low 1.4x, and it rode the inner line of a long right bend (asked 0.0007 1/m, turned 0.002); six drives: 0.216-0.218.
    # Not lower: below the real edge small corrections are swallowed. Route following has its own measured curve.
    lane_edge_below: float = 0.020


class ActuatorMapper:
    def __init__(self, cfg: ActuatorConfig | None = None) -> None:
        self.cfg = cfg or ActuatorConfig()
        self.lat = LateralController(self.cfg.lateral)
        self.u_prev = 0.0
        self.brake = Brake()
        # online-calibrated gain ratio (opbridge/steerid.py GainAdapter; > 1 = this car turns more than the table)
        self.gain_scale = 1.0

    def reset(self) -> None:
        self.u_prev = 0.0
        self.brake.reset()

    def steer(self, curvature: float, v: float, dt: float) -> float:
        """openpilot curvature (right turn positive, 1/m) → left stick X (+ = right).

        Basis: controlsd's curvature = −VM.calc_curvature(steering angle, left positive), latcontrol_pid uses
        get_steer_from_curvature(−desired_curvature), and the excessive actuation check multiplies it with the FRD-frame yaw
        rate (right positive) for comparison.
        """
        g = max(self.cfg.lateral.gains(max(v, 0.0)) * self.gain_scale, 1e-4)
        u = curvature * self.cfg.steer_boost / g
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

    def lane_stick(self, u: float, dz: float) -> float:
        """steer()'s output (deadzone-0 stick units) → stick value for a game with the left-stick deadzone dz on.

        steer_curve describes GTA6 with the deadzone at 0: a soft start (stick 0.10 → 6% effect). With the deadzone on, the
        response past it is linear: effect = (stick − dz) / (1 − dz). So take the effect behind u and map that. Before
        2026-12-19 u itself was mapped, which applied the soft-start correction twice: the car turned 2–4x the
        request at small commands, cut left curves and weaved (28 drives; 1.0x in 193 drives with the deadzone at 0)."""
        if dz > 0.0 and self.cfg.lateral.steer_curve:
            pts = sorted((float(a), float(b)) for a, b in self.cfg.lateral.steer_curve)
            u = math.copysign(float(np.interp(abs(u), [a for a, _ in pts], [b for _, b in pts])), u)
        return anti_deadzone(u, max(0.0, dz - self.cfg.lane_edge_below))

    def pedals(self, accel: float, v: float, dt: float = 0.01) -> tuple[float, float]:
        """openpilot desired acceleration (m/s²) → (R2, L2).

        Slowing down: less throttle down to ROLL_THROTTLE, which slows by roll_decel(), then Brake. The residual is left to
        openpilot's longcontrol integrator; at walking pace, where rolling does not slow, any request stops the car.
        """
        p = self.cfg.pedals
        if v < p.stop_speed and accel < p.coast_band:
            return 0.0, 0.0  # stopped and no acceleration needed: press nothing (L2 at standstill = reverse)
        thr = p.throttle_hold + p.throttle_per_speed * max(v, 0.0)
        if accel < 0.0:
            rd = roll_decel(v)
            if -accel < rd:
                return min(p.throttle_max, max(ROLL_THROTTLE, thr * (1.0 + accel / rd))), 0.0
            thr, brk = self.brake.step(-accel, v, dt)
            return thr, min(p.brake_max, brk)
        thr += p.throttle_per_accel * accel
        if v < p.launch_speed and accel > p.launch_accel:
            thr = max(thr, p.launch_throttle)
        return min(p.throttle_max, thr), 0.0

    def slow_at_least(self, decel: float, accel: float, v: float, own: tuple[float, float] | None = None) -> tuple[float, float]:
        """(R2, L2) that slow by `decel` (m/s², positive), or by more if openpilot itself asks for more (`accel`). own: the pedals of
        the SpeedTracker, never weakened. Its Brake starts afresh every pass while something else slows the car, so what openpilot
        asks for has to be pumped here."""
        thr, brk = self.pedals(min(-decel, accel), v)
        return (thr, brk) if own is None else (min(own[0], thr), max(own[1], brk))


# time points of openpilot longitudinalPlan.speeds (ModelConstants.T_IDXS[:CONTROL_N])
T_IDXS = [10.0 * (i / 32) ** 2 for i in range(33)]
CONTROL_T = T_IDXS[:17]


@dataclass
class SpeedTrackConfig:
    lookahead_s: float = 0.5  # track the planned speed this far ahead in openpilot's plan
    # GTA speed measurement (optical flow / odometry) lags by about 0.5–1 s: too much gain oscillates (measured at night on
    # 2026-11-20: sd 9.5 km/h; simulation with the delay: kp 0.10 / ki
    # 0.06 → fast car sd 7.0, kp 0.05 / ki 0.02 / band 1.5 → sd 1.1)
    kp: float = 0.05  # R2 per (m/s) of speed error
    ki: float = 0.02  # integral: learns "how much R2 this car needs to hold speed"
    i_init: float = 0.15
    i_max: float = 0.75
    ff_accel: float = 0.06  # feedforward of planned acceleration (per m/s²)
    brake_err: float = 0.8  # faster than the reference speed by more than this (m/s): no throttle, L2 if that is not enough
    ref_band: float = 1.5  # max lead/lag of the reference speed relative to the current speed (m/s)
    launch_speed: float = 1.5
    launch_throttle: float = 0.26
    # if the launch doesn't move the car, ramp up (2026-11-20 sedan: 0.26 pushed for
    # 1.3 s before it moved, it only went at 0.36 → taken for stuck, triggered reverse)
    launch_ramp_per_s: float = 0.15
    launch_throttle_max: float = 0.45
    stop_speed: float = 0.5
    start_accel: float = 0.1  # standing still: no throttle below this request (m/s²)
    # Release the throttle completely when the plan clearly decelerates (aTarget ≤ coast_accel). 2026-11-20: at a red light
    # the model wanted −1.9 m/s², the tracker's integral (the throttle that holds cruise) made it switch between
    # throttle 0.43 and brake 0.2 every half second, and it only decelerated 1.4 m/s² → ran into the intersection, AEB
    # stopped it in front of crossing traffic. ("Released" is ROLL_THROTTLE, which already slows by roll_decel(); more needs L2.)
    coast_accel: float = -0.5
    # ... but with feedback. Without it the throttle stayed at 0 and L2 stayed pressed however fast the car was slowing already:
    # 2026-12-19, D31, an empty ramp uphill: asked -0.5 to -1.3, got -2.0 to -2.7, and 59 km/h ended in a standstill. Over that day's
    # 3.5 h, 51 slow-downs without a lead car ended standing: asked -1.05, got -1.82 (medians), half of them braking although the car
    # was already slower than the reference. Now: slower than the reference by more than brake_err = no L2, and for a moderate
    # request (weaker than ease_accel) also part of the throttle that holds the speed. Below ease_min_mps only for requests weaker
    # than coast_accel: stopping a little early is better than creeping into a junction.
    # Since 2026-12-30 that part is `err_accel` below: throttle and L2 follow the wanted acceleration without a step.
    ease_accel: float = -1.5
    ease_min_mps: float = 8.0  # 6.0 still gave throttle 4-6 m before the standstill at recorded red lights (open-loop replay)
    # Kickdown (aggressive mode): openpilot's plan asks for ≥ kickdown_accel (the MPC has already considered the lead car:
    # asking this much = clear road ahead and far from the target speed) → go straight to the throttle limit. Return to
    # PI once measured acceleration ≥ kickdown_amax: openpilot's excessiveActuation locks the whole session when
    # measured acceleration stays above 4 m/s² (2 × ACCEL_MAX) for
    # a while, and GTA sports cars do 6–7 m/s² at full throttle.
    # Why (2026-11-28): when openpilot asked for 2.0 m/s², PI + feedforward (only 0.06 per m/s²) gave just R2 0.58, and the
    # actual acceleration was only 0.6–1.0 m/s²
    kickdown_accel: float = 0.0  # 0 = off
    kickdown_amax: float = 3.0
    # Kick down only while the speed at the end of the plan (about 10 s out) is still far enough away: near cruise speed
    # openpilot still asks for 2.0 m/s², and full throttle overshoots and then brakes, turning a 60 km/h cruise into
    # 44–65 km/h swings (2026-11-28 round 80, user: "the speed feels off")
    kickdown_err: float = 4.0  # m/s
    # Back off the throttle when measured acceleration exceeds accel_cap (accel_rolloff less per extra 1 m/s²), in every
    # mode: GTA cars reach 4–6 m/s² from standstill at half throttle, and openpilot's excessiveActuation locks the whole
    # session when locationd's acceleration is > 4 m/s² for 0.25 s (eight times 11-19 to 11-28, six of them at launch;
    # 11-28 round 86: 13→24 km/h in 0.6 s, locked after 47 minutes of continuous driving)
    accel_cap: float = 3.0
    accel_rolloff: float = 1.0
    # No L2 while the plan asks for more than this (m/s²): ahead of the reference by brake_err then only means less throttle.
    # The MPC replans from the current speed every cycle, so a positive aTarget says "faster than now"; braking contradicts it.
    # 2026-12-23 D156 (night, '97, set 60): the estimate overshot the true speed in 3 s waves (38 against 17 km/h after the
    # start, then 28 against 20), ran ahead of the reference (which may rise only 2 m/s²), and the tracker answered with
    # L2 0.05-0.11 while openpilot asked +2.0: 25 s at 19 km/h (GPS distance: 135 m), 9.3 s of L2. In all 123 drives since
    # 12-20: 261 s of L2 while openpilot asked > 1 m/s² (AEB not counted), mostly right after the start.
    no_brake_accel: float = 0.3
    # Requests between ease_accel (coast_accel below ease_min_mps) and no_brake_accel: wanted acceleration = plan + err_accel x (reference -
    # speed), and the pedals follow it without a step: the holding throttle at 0, none at engine braking, L2 only beyond that.
    # Before, 0.8 m/s above the reference (the speed estimate swings by 1.0) or a request of -0.5 took the throttle from 0.30 to 0
    # at once. That slowed the car by 1.2 m/s² for the 0 to 0.5 asked, and the driving model carries on a slowing it sees: the
    # "needless braking" (D376-D397, > 40 km/h, no car ahead: the step acted 17 % of the time, and in the 2 s before 27 of 32
    # braking wishes; wish < -0.5 in 0.3 % of the moments when the car had held its speed, in 12 % after it had slowed by > 1 m/s²).
    # Below ease_min_mps too since `Brake` can brake lightly: until then a request of -0.1 to -0.5 got the holding throttle, below 18 km/h
    # the car did not slow at all (65 s in 34 drives: asked -0.35, got -0.02), and D411 stopped a car's length behind the stop line.
    err_accel: float = 0.5  # 1/s
    hold_brake: float = 0.4  # how far the learned holding throttle may go below 0: a long way downhill needs steady L2


class SpeedTracker:
    """Track openpilot's longitudinal plan (aTarget): integrate the
    planned acceleration into a reference speed, then track it with PI.

    GTA cars differ a lot in "trigger → acceleration" (measured, same R2 0.45: an old pickup can't reach 20 km/h, a coupe
    shoots to 60), which a feedforward table can't cover; the PI integrator learns how much throttle this car needs to hold
    speed. Tracking "the planned speed 0.5 s ahead" directly doesn't work: the MPC replans from the current speed every
    cycle, so that error is always only a few tenths of a m/s (measured in the simulator: set to 50, it ran 61–68 km/h).
    Reference speed = ∫aTarget, clamped to the current speed ±band (so
    the integral doesn't drift away when stuck or against a wall).
    """

    def __init__(self, cfg: SpeedTrackConfig | None = None, throttle_max: float = 0.8) -> None:
        self.cfg = cfg or SpeedTrackConfig()
        self.throttle_max = throttle_max
        self.i = self.cfg.i_init
        self.e = 0.0
        self.v_ref: float | None = None
        self.brake = Brake()
        self.launch_s = 0.0  # how long the launch (low speed, asked to accelerate) has lasted: throttle ramps up

    def reset(self) -> None:
        self.e = 0.0
        self.brake.reset()
        self.v_ref = None  # the integral (this car's holding throttle) is kept
        self.launch_s = 0.0

    @property
    def launching(self) -> bool:
        """Launching with the throttle not yet at its maximum: the car not moving yet doesn't
        count as "stuck" (stuck detection starts timing only once the throttle is maxed)."""
        c = self.cfg
        return 0.0 < self.launch_s < (c.launch_throttle_max - c.launch_throttle) / max(1e-6, c.launch_ramp_per_s)

    def target(self, speeds: list[float]) -> float:
        import numpy as np

        return float(np.interp(self.cfg.lookahead_s, CONTROL_T[: len(speeds)], speeds))

    def step(self, v_plan: float, a_tgt: float, v: float, dt: float, a_meas: float | None = None,
             v_goal: float | None = None) -> tuple[float, float]:
        """v_plan: planned speed (only used as the reference starting point right after engaging);
        a_tgt: planned acceleration; v: current speed; a_meas: measured acceleration (for kickdown)."""
        c = self.cfg
        dt = max(0.0, min(0.2, dt))
        if self.v_ref is None:
            self.v_ref = v
        self.v_ref = max(v - c.ref_band, min(v + c.ref_band, self.v_ref + a_tgt * dt))
        v_tgt = self.v_ref
        if v < c.stop_speed and a_tgt < c.start_accel:
            # Also when the reference is still above us: it trails a car that stopped sooner than planned by up to ref_band,
            # and making up for that pushed the car through a red light at R2 0.36 (2026-12-19, opbridge_20261219_122011)
            # start_accel, not 0: waiting behind a car the plan flickers around zero (+0.002), which gave R2 0.34; the car did
            # not move, so the stuck recovery reversed into the barrier (2026-12-19, opbridge_20261219_131106)
            self.v_ref = max(0.0, v)
            self.launch_s = 0.0
            return 0.0, 0.0  # stopped: press nothing (L2 at standstill = reverse)
        e = v_tgt - v
        self.e = e
        if (c.ease_accel if v >= c.ease_min_mps else c.coast_accel) < a_tgt <= c.no_brake_accel:
            need = a_tgt + c.err_accel * e
            if need < 0.0 or a_tgt <= c.coast_accel:
                self.launch_s = 0.0
                self.i = max(-c.hold_brake if v >= c.ease_min_mps else 0.0, min(c.i_max, self.i + c.ki * e * dt))
                # near the creeping speed the car needs less and less throttle to hold its speed, down to ROLL_THROTTLE
                roll, hold = roll_decel(v), max(self.i, c.i_init)
                full = max(roll, ROLL_DECEL_A[1])
                u = (self.i * roll + hold * min(0.0, need)) / full
                if u < 0.0:
                    return self.brake.step(roll - u * full / hold, v, dt)
                return min(self.throttle_max, max(ROLL_THROTTLE, u)), 0.0
        if a_tgt <= c.coast_accel:
            # integral frozen: releasing the throttle is temporary,
            # the throttle needed to hold cruise is still remembered
            self.launch_s = 0.0
            if v < c.stop_speed:
                return 0.0, 0.0
            if e > c.brake_err:
                return ROLL_THROTTLE, 0.0
            return self._slow(a_tgt, e, v, dt)
        if e < -c.brake_err:  # the plan wants more speed: ease the throttle, never brake (D156)
            self.launch_s = 0.0
            self.i = max(0.0, self.i + c.ki * e * dt)
            return min(self.throttle_max, max(ROLL_THROTTLE, self.i + c.kp * e + c.ff_accel * a_tgt)), 0.0
        thr = self.i + c.kp * e + c.ff_accel * a_tgt
        if not (thr >= self.throttle_max and e > 0):  # stop integrating upwards while saturated (anti-windup)
            self.i = min(c.i_max, max(-c.hold_brake if v >= c.ease_min_mps else 0.0, self.i + c.ki * e * dt))
        if v < c.launch_speed and a_tgt > 0.3:
            self.launch_s += dt
            thr = max(thr, min(c.launch_throttle_max, c.launch_throttle + c.launch_ramp_per_s * self.launch_s))
        else:
            self.launch_s = 0.0
        if (c.kickdown_accel > 0 and a_tgt >= c.kickdown_accel and (a_meas is None or a_meas < c.kickdown_amax)
                and (v_goal is None or v_goal - v >= c.kickdown_err)):
            thr = self.throttle_max
        if a_meas is not None and c.accel_cap > 0 and a_meas > c.accel_cap:
            thr *= max(0.0, 1.0 - (a_meas - c.accel_cap) / max(c.accel_rolloff, 1e-3))
        return min(self.throttle_max, max(ROLL_THROTTLE if v >= c.stop_speed else 0.0, thr)), 0.0

    def _slow(self, a_tgt: float, e: float, v: float, dt: float) -> tuple[float, float]:
        """Pedals for the plan plus the correction towards the reference speed."""
        return self.brake.step(-a_tgt - self.cfg.err_accel * e, v, dt)


@dataclass
class SpeedPredictConfig:
    """Smith predictor: use the throttle/brake we sent to predict the speed change "the measurement hasn't seen yet".

    Speed is measured from the picture (optical flow + median + rate limit) and lags the true speed by about 1 s;
    throttle to wheels lags about 1 s too. openpilot's cruise loop (a = (v_cruise − v)/1 s) with these two delays
    oscillates around the set speed: free cruise in the game had a std of 4.7 km/h (rounds 70, 86–88), user: "the speed
    feels off". Compared in tools/cruise_sim.py after calibrating to the same swing: extrapolating forward
    (--speed-lead-s 1.0) cut the flat-road swing from 4.1/7.1 to 2.7/3.9 km/h (heavy/light car), this predictor to
    0.8/1.5; the same with a 50% vehicle-model error (the model only covers the delay
    part). One fixed parameter set is enough; no per-car identification needed.
    """

    delay_s: float = 1.3  # how far the measurement lags the true speed
    act_tau: float = 0.8  # first-order lag from throttle to wheels
    alpha: float = 3.0  # m/s² per unit throttle (fit for the van in round 70: 2.4)
    beta: float = 0.09  # drag 1/s
    coast: float = 0.7  # coasting deceleration with throttle released, m/s²
    k_brake: float = 8.0  # m/s² per unit L2
    max_corr: float = 3.0  # correction limit m/s
    min_speed: float = 3.0  # no correction below this speed (launch, stuck: let openpilot see the raw speed)


class SpeedPredictor:
    def __init__(self, cfg: SpeedPredictConfig | None = None, dt: float = 0.01) -> None:
        self.cfg = cfg or SpeedPredictConfig()
        self.n = max(1, int(round(self.cfg.delay_s / dt)))
        self.reset()

    def reset(self) -> None:
        self.thr_eff = 0.0
        self.buf: list[float] = []
        self.corr = 0.0

    def step(self, thr: float, brk: float, v_meas: float, dt: float) -> float:
        """Call once after sending (thr, brk): returns the correction
        (m/s); openpilot / speed tracking use v_meas + correction."""
        c = self.cfg
        self.thr_eff += (dt / (c.act_tau + dt)) * (thr - self.thr_eff)
        a = (c.alpha * self.thr_eff - c.beta * v_meas) if self.thr_eff > 0.02 else -c.coast
        a -= c.k_brake * brk
        self.buf.append(a * dt)
        if len(self.buf) > self.n:
            del self.buf[: len(self.buf) - self.n]
        self.corr = max(-c.max_corr, min(c.max_corr, sum(self.buf))) if v_meas >= c.min_speed else 0.0
        return self.corr


def yaw_to_steering_deg(vm, yaw_rate_left: float, v: float, roll: float = 0.0) -> float:
    """Observed yaw rate (left positive) → simulated steering angle (deg, left
    positive), using openpilot's own vehicle model (consistent with paramsd).

    VehicleModel itself is left positive (calc_curvature has the same sign as
    steering angle); controlsd negates it to get right-positive curvature.
    """
    if v < 1.0:
        return 0.0
    curv = yaw_rate_left / v
    return math.degrees(vm.get_steer_from_curvature(curv, v, roll))
