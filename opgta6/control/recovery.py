"""Stuck recovery: driving forward into something and getting stuck (throttle applied but speed ≈ 0) -> brake to a stop -> hold R3 (look back) and reverse -> stop -> a short straight push forward -> hand back to normal control.

Rear AEB: R3 is held from the braking stage so the camera turns to the rear; the caller passes in the nearest obstacle on the reversing path seen in the look-back view (rear).
If a person or car is behind, don't reverse yet (wait for it to leave, at most rear_wait_s); if one appears while reversing, press R2 to stop backing up.

Counter-steer while reversing: if the path is to the left (target curvature > 0) steer right, so reversing swings the nose left toward the path; the opposite if the path is to the right.
While reversing, GTA turns the camera to the rear (immediately while R3 is held) and only turns it back once you drive forward -> the final "push forward" stage
lets the chase camera get back behind the car so perception (minimap, openpilot) can make sense of the view.

R3 is a button: rpbridge only actually sends it when --allow-buttons permits R3 (0x0800); without that it still reverses, but the camera won't turn right away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..protocol import BTN_R3


@dataclass
class RecoveryConfig:
    enabled: bool = True
    stuck_throttle: float = 0.25  # throttle at least this large
    stuck_speed_mps: float = 0.6  # speed below this value
    # for this long -> stuck. 681 recorded starts from standstill: 95 % move within 1.6 s of throttle, 99 % within 3.3 s; of the cars
    # still standing after 1.5 s at least 24 % moved by themselves. D30: reversed at a red light after 1.5 s, off the road, carjacked
    stuck_time_s: float = 3.0
    # A brief break (throttle released for a moment) does not clear it: when openpilot is stuck it lifts the throttle every 1–2 s (the model sometimes asks for −0.5),
    # and the timer used to restart on every lift -> on 2026-11-20 it pushed 12 s against a rock pile by the river without triggering recovery and finally drove into the river
    stuck_gap_s: float = 1.0
    # A heavy vehicle launching slowly is not stuck: if speed rose by stuck_rising_dv over the last stuck_rising_s seconds -> it is accelerating, so hold off (grace up to stuck_max_s).
    # 2026-11-21 run 66: a box van launched in a parking lot at 0.26 throttle and only reached 0.39 m/s after 1.5 s -> treated as stuck, reversed into a boat rack
    stuck_rising_dv: float = 0.1
    stuck_rising_s: float = 1.0
    stuck_max_s: float = 4.0
    # Intermittent pushing: openpilot's plan jumps between +2 and −0.5 m/s² every second (an on-and-off "lead car" a few meters ahead); each throttle release
    # longer than stuck_gap_s reset the continuous timer -> on 2026-11-21 run 72 it pushed for 33 s before recovering. Accumulate the "throttle but no movement" time instead,
    # and reset only once the car really moves (≥ stuck_speed_mps for stuck_moving_s)
    stuck_accum_s: float = 3.0
    stuck_moving_s: float = 0.5
    # Pushing something along: never slower than stuck_speed_mps, so not "stuck". 2026-12-19, D20: an equipment cabinet in front of the
    # bumper, 3.5 km/h at throttle 0.3 and at 0.5 alike, for 70 s. A heavy truck launching looks the same at 0.3, but gets
    # faster at 0.5; in 30 h of recordings these limits are met 4 times, twice by that cabinet
    drag_throttle: float = 0.4  # throttle at least this large
    drag_speed_mps: float = 1.7  # yet slower than this (and faster than stuck_speed_mps)
    drag_gain_mps: float = 0.5  # and not this much faster than at the slowest moment
    drag_time_s: float = 4.0  # for this long
    drag_window_s: float = 60.0  # max_attempts within this: one round takes 10-13 s, so window_s would never be reached
    stop_s: float = 0.6  # 1. brake to a stop
    stop_brake: float = 0.5
    still_v: float = 0.5  # m/s: below this counts as stopped (no L2 during the braking stage)
    # No speed reading (optical flow has nothing to track): the last value stays, so a moving car looks stopped. Pause the timers this
    # long at most. 2026-12-19: in all 10 recorded recoveries that began like that the car was turning (9-135 deg); D11 reversed away
    # from a road it was driving on correctly and ended in the river
    blind_max_s: float = 6.0
    reverse_s: float = 3.0  # 2. reverse (GTA: L2 once stopped = reverse)
    reverse_l2: float = 0.8
    reverse_steer: float = 0.6  # steering amount while reversing
    reverse_steer_min_k: float = 0.003  # |target curvature| below this (path nearly straight) -> alternate sides (nose left the first time)
    reverse_blocked_s: float = 1.0  # speed still ≈ 0 after reversing this long -> blocked behind too, end reversing early
    look_back: bool = True  # hold R3 (look back) while reversing; pressed from the braking stage so the camera is already on the rear before reversing
    # Rear AEB: before and during reversing, block the reverse using the look-back view (the caller passes rear = nearest obstacle behind).
    # 2026-11-21 run 37: reversed for 3 s during a deliberate turnaround in a sawmill without seeing behind -> hit a worker -> one-star wanted level, dragged out of the car
    rear_check: bool = True
    # Detections this long after pressing R3 show the rear view. Measured 2026-11-21 (time for the minimap arrow to turn 90°): 0.7–0.85 s.
    # If the caller knows when the camera actually turned (rear's third value), that is used; this time is only the fallback
    look_settle_s: float = 1.0
    rear_gap_m: float = 2.5  # don't reverse if an obstacle is closer than this to the rear bumper (while reversing -> stop backing up)
    rear_ttc_s: float = 1.2  # or closer than "speed × this"
    rear_obs_wait_s: float = 1.0  # no rear-view detection yet when braking ends: wait at most this much longer
    rear_wait_s: float = 3.0  # person/car behind before reversing: wait for it to leave; if still there, give up this attempt (hand back to normal control)
    rear_stop_s: float = 0.35  # obstacle found behind while reversing: press R2 to stop backing up
    rear_stop_r2: float = 0.5
    coast_s: float = 0.8  # 3. release and coast to a stop
    # Tap R3 again while coasting: after R3 was held to look back while reversing, GTA's camera stays looking back once released (it doesn't turn back on its own while stopped);
    # a second tap brings it back behind the car after about 1 s. Measured 2026-11-21 (manual experiment after run 69): without the tap, the push forward and the route following after it
    # still had the camera facing backward -> the minimap route was reversed and AEB took the vehicle's own cargo box for an obstacle 1.7 m away
    cam_reset_gap_s: float = 0.15  # release for this long first (GTA must see the release to treat the next press as a new one)
    cam_reset_s: float = 0.4
    forward_s: float = 1.5  # 4. push forward (lets the chase camera turn back behind the car), keep steering to the same side as while reversing
    forward_r2: float = 0.3
    forward_steer: float = 0.35
    max_attempts: int = 3  # maximum attempts within window_s; beyond that give up (disengage)
    window_s: float = 30.0
    # Retries within the same window_s escalate: (reverse time ×, reverse steer ×, forward time ×, forward steer ×), steer capped at 0.95.
    # The second try keeps the same side (switching would turn the nose back to where the first try moved it from); the third switches sides.
    # 2026-11-22 offline stats over 316 real recoveries from 11-21/22: 134 times it reversed about 3.3 m and got stuck again less than 3 m forward;
    # 20 of 105 stuck events still weren't free after 5 tries — every move was the same size and straight paths alternated sides, so the nose swung back and hit the same thing again
    escalate: tuple = ((1.0, 1.0, 1.0, 1.0), (1.5, 1.45, 1.5, 1.8), (1.5, 1.6, 1.7, 2.3))
    # Deliberate turnaround (K-turn): full lock both reversing and forward, with a longer forward leg. Used when the route is behind the car: a full-lock forward U-turn runs off narrow roads
    # (2026-11-21 run 54: a semi tractor did a full-lock forward U-turn on a two-lane road -> went off the shoulder and got stuck in bushes and rocks)
    turnaround_steer: float = 0.95
    turnaround_forward_s: float = 2.0
    turnaround_forward_r2: float = 0.3


@dataclass
class RecoveryOutput:
    phase: str
    steer: float = 0.0  # + = right
    throttle: float = 0.0
    brake: float = 0.0  # L2 (in the reverse stage = reverse throttle)
    buttons: int = 0
    give_up: bool = False


class StuckRecovery:
    def __init__(self, cfg: RecoveryConfig | None = None) -> None:
        self.cfg = cfg or RecoveryConfig()
        self.reset()

    def reset(self) -> None:
        self.phase = "idle"
        self.t_phase = 0.0
        self.stuck_since: float | None = None
        self.v_hist: list[tuple[float, float]] = []  # recent speeds under normal control (to tell whether it is still accelerating)
        self.push_accum = 0.0  # accumulated time with throttle but no movement (s)
        self.drag_hist: list[tuple[float, float]] = []  # speeds while crawling with strong throttle
        self.t_prev: float | None = None
        self.moving_since: float | None = None
        self.blind_since: float | None = None  # since when there is no speed reading
        self.push_t = -1e9  # last time with "throttle applied but speed ≈ 0"
        self.attempts: list[float] = []
        self.rev_steer = 0.0
        self.level = 0  # which retry this is within window_s (0 = first try)
        self.last_sign = 0.0  # steering direction of the previous reverse
        self.rev_s = self.cfg.reverse_s
        self.fwd_s = self.cfg.forward_s
        self.fwd_steer = self.cfg.forward_steer
        self.count = 0  # total recoveries (for the HUD / logs)
        self.turnarounds = 0  # deliberate turnaround count
        self.side = 1.0  # side to go around when the path is straight: +1 = steer right while reversing (nose goes left); alternates each time
        self.look_t = -1e9  # time R3 (look back) started being held
        self.kturn = False  # this is a deliberate turnaround (full lock reversing and forward)
        self.rear_aborts = 0  # times it didn't reverse / stopped backing up because of an obstacle behind (for caller messages)

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def _rising(self, t: float, v_est: float | None) -> bool:
        """Faster by stuck_rising_dv or more than stuck_rising_s seconds ago (the slowest point in that 0.5 s), i.e. still accelerating.
        Takes the minimum: at the moment of launch optical flow often measures a short stretch of backward motion (2026-11-21 run 67: −0.7 m/s), so |v| is high at that instant."""
        c = self.cfg
        if v_est is None:
            return False
        old = [v for tt, v in self.v_hist if t - tt >= c.stuck_rising_s]
        return bool(old) and v_est - min(old) >= c.stuck_rising_dv

    def _dragging(self, t: float, throttle_cmd: float, v_est: float | None) -> bool:
        """Strong throttle for drag_time_s and the car only crawls, without getting faster: it is pushing something along."""
        c, h = self.cfg, self.drag_hist
        if v_est is None or throttle_cmd < c.drag_throttle or not c.stuck_speed_mps <= v_est < c.drag_speed_mps or (h and t - h[-1][0] > 0.5):
            h.clear()
            return False
        h.append((t, v_est))
        while t - h[0][0] > c.drag_time_s:
            h.pop(0)
        if t - h[0][0] < c.drag_time_s - 0.15:
            return False
        last = [v for tt, v in h if t - tt <= 0.5]
        return sum(last) / len(last) - min(v for _, v in h) < c.drag_gain_mps

    def _start(self, t: float, k_target: float, side_hint: float | None, window_s: float) -> RecoveryOutput | None:
        """Stuck: begin the sequence (phase "stop"), or give up after max_attempts within window_s."""
        c = self.cfg
        self.stuck_since = None
        self.push_accum = 0.0
        self.drag_hist.clear()
        self.attempts = [a for a in self.attempts if t - a < window_s] + [t]
        if len(self.attempts) > c.max_attempts:
            self.attempts = []
            return RecoveryOutput("give_up", brake=c.stop_brake, give_up=True)
        self.count += 1
        self.kturn = False
        lv = self.level = min(len(self.attempts) - 1, len(c.escalate) - 1)
        mr, ms, mf, mfs = c.escalate[lv]
        # Reverse direction: path to the left (k > 0) -> steer right so reversing turns the nose left; path nearly straight -> alternate sides per stuck event.
        # Retries for the same stuck event: second try same side, larger; third and later switch sides
        if lv == 0 or self.last_sign == 0.0:
            if abs(k_target) < c.reverse_steer_min_k and side_hint:
                # The blocking object is visible (illegally parked car, person): go around the other side. Offline simulation (tools/recovery_sim.py):
                # a wrong blind guess costs 1–2 extra tries
                sign = math.copysign(1.0, side_hint)
            elif abs(k_target) < c.reverse_steer_min_k:
                sign = self.side
                self.side = -self.side
            else:
                sign = math.copysign(1.0, k_target)
        elif lv == 1:
            sign = self.last_sign
        else:
            sign = -self.last_sign
        self.last_sign = sign
        self.rev_steer = sign * min(0.95, c.reverse_steer * ms)
        self.rev_s = c.reverse_s * mr
        self.fwd_s = c.forward_s * mf
        self.fwd_steer = min(0.95, c.forward_steer * mfs)
        self._enter("stop", t)
        return None

    def _rear(self, rear: tuple | None, v_est: float | None) -> str:
        """Rear status: "clear" / "blocked" / "unknown" (no detection since the camera turned yet) / "off" (no rear perception).
        rear = (detection time, distance from rear bumper to nearest obstacle in m (none = inf)[, time the camera was confirmed facing back (None = not yet)])."""
        c = self.cfg
        if rear is None or not (c.rear_check and c.look_back):
            return "off"
        t_obs, gap = rear[0], rear[1]
        t_back = rear[2] if len(rear) > 2 else None
        settled = (t_back is not None and t_back >= self.look_t and t_obs > t_back) or t_obs >= self.look_t + c.look_settle_s
        if not settled:
            return "unknown"  # still the frame from before the camera turned (it shows the obstacle in front)
        return "blocked" if gap < max(c.rear_gap_m, (v_est or 0.0) * c.rear_ttc_s) else "clear"

    def update(self, t: float, *, engaged: bool, throttle_cmd: float, v_est: float | None,
               k_target: float, rear: tuple[float, float] | None = None,
               side_hint: float | None = None, v_fresh: bool = True) -> RecoveryOutput | None:
        """Called every control tick. Returns None = normal control; otherwise output the returned value (overrides normal control).
        rear: nearest obstacle on the reversing path in the look-back view (detection time, distance m); None = no rear perception (reverse blind as before).
        side_hint: which side the thing blocking the car is on, i.e. which way to go around (> 0 = go around to the left, same sign as k_target; None = unknown).
        Used on the first attempt when the path is straight, instead of guessing by alternating sides.
        v_fresh: False = v_est is an old value, there is no speed reading right now (the stuck timers pause)."""
        c = self.cfg
        look = BTN_R3 if c.look_back else 0
        if not c.enabled or not engaged:
            self.phase, self.stuck_since = "idle", None
            return None
        self.blind_since = None if v_fresh else (self.blind_since if self.blind_since is not None else t)
        if self.phase == "idle" and self.blind_since is not None and t - self.blind_since < c.blind_max_s:
            gone = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
            self.t_prev, self.push_t = t, self.push_t + gone
            self.stuck_since = None if self.stuck_since is None else self.stuck_since + gone
            return None
        if self.phase == "idle":
            if v_est is not None:
                self.v_hist = [h for h in self.v_hist if t - h[0] < c.stuck_rising_s + 0.5] + [(t, v_est)]
            slow = v_est is None or v_est < c.stuck_speed_mps
            pushing = throttle_cmd >= c.stuck_throttle and slow
            dt = 0.0 if self.t_prev is None else min(0.2, max(0.0, t - self.t_prev))
            self.t_prev = t
            rising = self._rising(t, v_est)
            if slow:
                self.moving_since = None
            else:
                self.moving_since = self.moving_since if self.moving_since is not None else t
                if t - self.moving_since >= c.stuck_moving_s:
                    self.push_accum = 0.0
            if pushing and not rising:
                self.push_accum += dt
            if pushing:
                self.push_t = t
            # throttle but not moving; a brief throttle release (< stuck_gap_s) while the car still hasn't moved -> keep counting
            if slow and (pushing or (self.stuck_since is not None and t - self.push_t < c.stuck_gap_s)):
                if self.stuck_since is None:
                    self.stuck_since = t
                if pushing and ((t - self.stuck_since >= c.stuck_time_s
                                 and (not rising or t - self.stuck_since >= c.stuck_max_s))
                                or self.push_accum >= c.stuck_accum_s):
                    gave_up = self._start(t, k_target, side_hint, c.window_s)
                    if gave_up is not None:
                        return gave_up
            else:
                self.stuck_since = None
            if self._dragging(t, throttle_cmd, v_est) and self.phase == "idle":
                gave_up = self._start(t, k_target, side_hint, c.drag_window_s)
                if gave_up is not None:
                    return gave_up
            if self.phase == "idle":
                return None
        el = t - self.t_phase
        if self.phase == "stop":
            rs = self._rear(rear, v_est)
            # only press L2 to brake while still rolling forward; once stopped, L2 = reverse (would back up before looking behind) -> only press R3 to turn the camera
            moving = v_est is None or v_est > c.still_v
            if el < c.stop_s:
                return RecoveryOutput("stop", brake=c.stop_brake if moving else 0.0, buttons=look)
            if rs == "unknown" and el < c.stop_s + c.rear_obs_wait_s:
                return RecoveryOutput("stop", buttons=look)  # wait for a detection after the camera turns
            if rs == "blocked":
                self.rear_aborts += 1
                self._enter("rear_wait", t)
            else:
                self._enter("reverse", t)
        if self.phase == "rear_wait":
            # stay stopped (no L2: L2 while stopped = reverse), keep looking back, wait for the person/car behind to leave
            rs = self._rear(rear, v_est)
            if rs != "blocked":
                self._enter("reverse", t)
            elif t - self.t_phase >= c.rear_wait_s:
                self._enter("idle", t)
                return None
            else:
                return RecoveryOutput("rear_wait", buttons=look)
        if self.phase == "reverse":
            el_r = t - self.t_phase
            blocked = el_r >= c.reverse_blocked_s and v_est is not None and abs(v_est) < 0.3
            if self._rear(rear, v_est) == "blocked":
                self.rear_aborts += 1
                self._enter("rear_stop", t)
            elif el_r >= self.rev_s or blocked:
                self._enter("coast", t)
            else:
                return RecoveryOutput("reverse", steer=self.rev_steer, brake=c.reverse_l2, buttons=look)
        if self.phase == "rear_stop":
            # person/car appears behind while reversing: tap R2 to stop backing up (R2 = brake while rolling backward), then coast to a stop -> forward as usual
            if t - self.t_phase >= c.rear_stop_s:
                self._enter("coast", t)
            else:
                return RecoveryOutput("rear_stop", throttle=c.rear_stop_r2, buttons=look)
        if self.phase == "coast":
            el_c = t - self.t_phase
            if el_c >= c.coast_s:
                self._enter("forward", t)
            else:
                tap = c.look_back and c.cam_reset_gap_s <= el_c < c.cam_reset_gap_s + c.cam_reset_s
                return RecoveryOutput("coast", buttons=BTN_R3 if tap else 0)
        if self.phase == "forward":
            if t - self.t_phase >= (c.turnaround_forward_s if self.kturn else self.fwd_s):
                self._enter("idle", t)
                return None
            # steered right while reversing (nose turned left) -> steer left going forward, continuing around the obstacle's left side
            f_steer = c.turnaround_steer if self.kturn else self.fwd_steer
            fwd_steer = 0.0 if self.rev_steer == 0.0 else -math.copysign(f_steer, self.rev_steer)
            return RecoveryOutput("forward", steer=fwd_steer,
                                  throttle=c.turnaround_forward_r2 if self.kturn else c.forward_r2)
        return None

    def trigger_turnaround(self, t: float, k_target: float) -> bool:
        """Deliberate reverse turnaround (when the route is behind the car): same sequence as recovery (brake to a stop -> hold R3 and reverse with counter-steer -> forward),
        but not counted as "stuck" and not counted toward giving up. k_target > 0 = route to the left (steer right while reversing -> nose turns left)."""
        if self.phase != "idle" or not self.cfg.enabled:
            return False
        c = self.cfg
        self.rev_steer = math.copysign(c.turnaround_steer, k_target if k_target != 0 else self.side)
        self.rev_s, self.level = c.reverse_s, 0
        self.kturn = True
        self.turnarounds += 1
        self._enter("stop", t)
        return True

    def _enter(self, phase: str, t: float) -> None:
        if phase == "stop":
            self.look_t = t  # hold R3 from the braking stage
            self.v_hist = []
            self.push_accum = 0.0
        if phase == "idle":
            self.t_prev = None
        self.phase, self.t_phase = phase, t
