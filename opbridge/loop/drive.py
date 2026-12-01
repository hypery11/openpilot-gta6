"""Per-control-cycle decisions: openpilot / route following / stuck recovery / AEB → sticks and triggers.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import time
from dataclasses import replace
from opbridge.actuators import anti_deadzone
from opgta6.protocol import BTN_R3, CMD_AUTOPILOT, Pad, stick_from_float, trigger_from_float
from opbridge.turnassist import (route_is_behind, route_side)


class DriveMixin:
    def _drive(self, active: bool, v: float, now: float, fresh: bool) -> None:
        if self._maybe_on_foot(now):
            # --bike needs 15 s of continuous on-foot looks before declaring we got off (seen from behind, the rider
            # often hides the motorcycle). L2/R2 must not be sent meanwhile: on foot they aim and fire (2026-11-27
            # run 29: after a crash the recovery kept pressing L2 and R2 to reverse) → send nothing and restart recovery
            if self.recovery.active:
                self.recovery.reset()
            self.rec_phase = ""
            self.out = (0.0, 0.0, 0.0)
            if self.sender is not None:
                self.sender.send(Pad(), 0)
            return
        if self._carjack_escape(now, v):
            return
        if self.turn is not None and self.turn.manual:
            # The bridge follows the route line itself (opbridge/turnassist.py RouteFollower): turns at intersections,
            # after a turn until openpilot can see lanes, and when stopped where no lanes are visible. AEB still applies
            # (intersections often have pedestrians); stuck → the same reverse recovery.
            # Yaw rate (left positive) for delay compensation: with yaw compensation on, the virtual camera turns with
            # the car's heading → camera odometry measures the car's own yaw rate
            yr = self.vc_vy[1] if self.vc_vy is not None else None
            st_, thr_, brk_ = self.follower.step(now, self._follow_path(now), v, yaw_rate=yr)
            # route-follow curvature (left positive → right positive), for the AEB corridor
            self.path_curv = -self.follower.kappa
            if self.follower.info.get("lost"):
                self.follow_lost_t = self.follow_lost_t or now
                if now - self.follow_lost_t > self.sup.route_lost_s:
                    self.turn.cancel(now, f"GPS route lost for {self.sup.route_lost_s:g} s while following it")
                    print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
            else:
                self.follow_lost_t = None
            # Camera > 60° off the back of the car: the minimap route was rotated back with a wrong arrow angle and the
            # AEB ego mask does not line up (2026-11-21 run 69: braked 15 s for our own cargo box seen as a 1.7 m
            # obstacle, then triggered the "go around a parked obstacle"
            # reverse) → stop first, let R3 pull the camera back, then go.
            # No L2 while stopped (L2 while stopped = reverse)
            # 35–60° keeps driving: the chase camera lags this much in slow sharp turns anyway, and the route is already
            # rotated back into the car frame by the arrow angle; the R3 reset still fires at 35° (runs 71–73: camera >
            # 35° off for 9–13% of route following, only 2–4% of it at
            # 35–100°; the rest was after looking back while reversing)
            if self._cam_misaligned(now, 60.0):
                thr_, brk_ = 0.0, (0.3 if v > 0.8 else 0.0)
            aeb_mode = self.aeb.update(now, v) if self.aeb is not None else ""
            want_go = thr_ > 0.0
            if aeb_mode:
                thr_, brk_ = self.aeb.pedals(thr_, brk_, v)
            # Held in place by AEB while route following (a parked car or van ahead): still there after 15 s → reverse
            # and go around on the route's side (not done when openpilot
            # drives: in a traffic jam the lead car will move)
            if aeb_mode == "brake":
                self.aeb_brake_t = now
            # 2 s memory: detections flicker, so the timer must not reset on the first gap
            if (aeb_mode or now - self.aeb_brake_t < 2.0) and want_go and v < 0.3:
                self.aeb_block_t = self.aeb_block_t or now
            else:
                self.aeb_block_t = None
            rec = None
            # Route behind us (needs a U-turn) and the car is slow: K-turn (reverse at full lock → forward at full lock)
            # instead of a wide full-lock loop forward that runs off the road (2026-11-21 run 54: a semi truck turning
            # that way on a two-lane road went off the shoulder into a rock pile). At most 5 per minute
            fp = self._follow_path(now)
            # Camera must be behind the car, and 1.5 s past an R3 reset so it has swung back: with the camera far off,
            # the minimap rotation and arrow angle disagree → the route looks like it is behind (2026-11-21 run 66:
            # camera 131° off → R3 reset → instant "route behind" K-turn, reversed into a boat rack)
            cam_ok = not self._cam_misaligned(now, self.sup.cam_reset_deg_driving) and now - self.cam_reset_t > self.sup.cam_settle_s
            behind = fp is not None and route_is_behind(fp) and v < 3.0 and cam_ok
            self.behind_since = (self.behind_since or now) if behind else None
            self.kturn_ts = [x for x in self.kturn_ts if now - x < self.sup.kturn_window_s]
            # No K-turn in traffic (run 93: queued on a drawbridge, navigation re-routed → route behind → reversed into
            # the van next to us → its driver got out and attacked): in traffic (_in_traffic) → no U-turn, drive
            # straight ahead for 12 s (_go_forward); openpilot takes over once it sees lanes and GTA re-routes
            in_traffic = self._in_traffic(now)
            if behind and in_traffic and not self.recovery.active and now >= self.fwd_until:
                self._go_forward(now, "GPS route is behind us")
            if now < self.fwd_until and not self.recovery.active:
                # Drive straight ahead slowly (AEB still in charge): openpilot
                # takes over once it sees lanes, and GTA re-routes too
                st_ = 0.0
                thr_, brk_ = (0.25, 0.0) if v < 4.0 else (0.0, 0.2 if v > 6.0 else 0.0)
                if aeb_mode:
                    thr_, brk_ = self.aeb.pedals(thr_, brk_, v)
            if (fresh and self.behind_since is not None and now - self.behind_since > self.sup.route_behind_s and not self.recovery.active
                    and len(self.kturn_ts) < self.sup.kturn_max and not in_traffic):
                y = route_side(fp)
                side = 0.05 if (y is None or y > -0.5) else -0.05  # directly behind → turn around to the left
                if self.recovery.trigger_turnaround(now, side):
                    self.kturn_ts.append(now)
                    self.behind_since = None
                    print(f"[opbridge] GPS route is behind us -> K-turn ({'left' if side > 0 else 'right'})", flush=True)
            # 15 s: a queued lead car at an intersection will move; measured: reversing after 2.5 s skewed the car in
            # traffic and made things worse. Just handed over because "openpilot blocked by a stationary obstacle for
            # 25 s": go around after 3 s (2026-11-21, the user's assisted drive:
            # open lot under an overpass, reversing started only after 25 s + 15 s)
            block_wait = self.sup.parked_wait_handoff_s if self.parked_ho.keep_route(now) else self.sup.parked_wait_s
            if fresh and self.aeb_block_t is not None and now - self.aeb_block_t > block_wait and not self.recovery.active:
                self.aeb_block_t = None
                side = self.follower.kappa or (0.01 if self.out[0] < 0 else -0.01)
                ob = self.aeb.obs if self.aeb is not None else None
                if ob is not None and now - self.aeb.obs_t < 2.0:
                    # Go around the obstacle's other side: box center on the right of the frame → go left (2026-11-22:
                    # an illegally parked van blocked the right half of the lane)
                    cx = 0.5 * (ob.box[0] + ob.box[2])
                    if abs(cx - 0.5) > 0.03:
                        side = 0.01 if cx > 0.5 else -0.01
                if self.recovery.trigger_turnaround(now, side):
                    print(f"[opbridge] route following blocked by a parked obstacle -> reversing around it "
                          f"(then {'left' if side > 0 else 'right'})", flush=True)
            if fresh:
                rec = self.recovery.update(now, engaged=True, throttle_cmd=0.0 if aeb_mode else thr_,
                                           v_est=max(v, self.v_abs), k_target=self.follower.kappa, rear=self._rear_obs(),
                                           side_hint=self._stuck_side(now))
                self._note_rear_abort()
            if rec is not None:
                self.rec_phase = rec.phase
                # AEB corridor while looking back: the reversing path does not use the route-follow curvature
                self.path_curv = 0.0
                if rec.give_up:
                    self.gave_up_until = now + self.sup.give_up_pause_s
                    self.turn.cancel(now, "stuck while following the GPS route")
                    print(f"[opbridge] stuck recovery gave up while following the route -> stop for "
                          f"{self.sup.give_up_pause_s:g} s", flush=True)
                self.follower.reset()
                rec = self._rec_front_guard(rec, now, v)
                self.out = (rec.steer, rec.throttle, rec.brake)
                if self.sender is not None:
                    self.sender.send(Pad(buttons=rec.buttons, lx=self._lx(rec.steer), r2=trigger_from_float(rec.throttle),
                                         l2=trigger_from_float(rec.brake)), CMD_AUTOPILOT)
                return
            self.rec_phase = ""
            self._learn_steering(now, st_, yr, v)
            self.mapper.reset()
            self.mapper.u_prev = st_  # when handing back to openpilot, steering continues from here
            self.speed_tracker.reset()
            self.out = (st_, thr_, brk_)
            self.driving = self.sender is not None
            # Camera swung to the side/back (> 35°) while route following: tap R3 right away to bring it behind the car.
            # After holding R3 in reverse recovery, GTA's camera stays looking back and the minimap flips with it → the
            # route ends up behind the arrow, out of view → route following
            # gives up after 4 s (2026-11-21 run 50, over and over).
            # Resetting only when stopped (the not-engaged branch of _drive) is too late
            if self._cam_misaligned(now, self.sup.cam_reset_deg_driving) and now - self.cam_reset_t > self.sup.cam_reset_every_s:
                self.cam_reset_t = now
                print(f"[opbridge] camera is {self.arrow[1]:+.0f} deg off while following the route -> R3 camera reset",
                      flush=True)
            r3 = BTN_R3 if now - self.cam_reset_t < self.sup.cam_reset_press_s else 0
            if self.sender is not None:
                self.sender.send(Pad(buttons=r3, lx=self._lx(st_), r2=trigger_from_float(thr_),
                                     l2=trigger_from_float(brk_)), CMD_AUTOPILOT)
            return
        act = self.car.sm["carControl"].actuators
        accel, curv = float(act.accel), float(act.curvature)
        # for the AEB corridor (right positive); route following sets its own above
        self.path_curv = curv if active else 0.0
        thr = brk = steer = 0.0
        if active:
            # The low-speed lateral gate (--lat-min-speed, default 6 m/s) normally suppresses jerky steering from
            # curvature noise at low speed; but intersection turns happen at 10–20 km/h → lowered to 1.5 m/s during a
            # navigation turn (measured 2026-11-20: openpilot wanted a right turn of +0.029,
            # steering was zeroed and the car went straight through the intersection)
            turning = self.turn is not None and self.turn.phase == "turn"
            self.mapper.cfg.lat_min_speed = min(self.args.lat_min_speed, 1.5) if turning else self.args.lat_min_speed
            self.mapper.cfg.lat_blend_mps = 1.0 if turning else 2.0
            ga = self.gain_adapt
            if ga is not None:
                if self.gain_adapt_reset:
                    self.gain_adapt_reset = False
                    self.gain_adapt_said = None
                    ga.reset()  # car change
                self.mapper.gain_scale = ga.scale(v)
            steer = self.mapper.steer(curv, v, 0.01)
            if ga is not None and fresh and self.vc_vy is not None and v >= self.mapper.cfg.lat_min_speed \
                    and abs(steer) < 0.95 * self.mapper.cfg.stick_max:
                ga.add(now, curv, self.vc_vy[1], v)
                if ga.update(now):
                    sc = [round(x, 2) for x in ga.scales]
                    if self.gain_adapt_said is None or max(abs(a - b) for a, b in zip(sc, self.gain_adapt_said)) >= 0.05:
                        self.gain_adapt_said = sc
                        print(f"[opbridge] steering gain of this vehicle (actual / table, by speed band): {sc} "
                              f"(estimates {ga.last_est})", flush=True)
            lp = self.sm["longitudinalPlan"]
            if len(lp.speeds) >= 2 and self.sm.alive["longitudinalPlan"]:
                # Track openpilot's planned speed (following, cruise),
                # not the longcontrol acceleration it tunes for real cars
                a_plan = float(lp.aTarget)
                if self.gas_override:
                    # driver is accelerating: reference speed restarts from the speed at release (integral kept)
                    self.speed_tracker.reset()
                # No lane markings: speed limit (ease off when above the cap). Seeing only road edges (dirt roads, farm
                # tracks, parking lots) counts too: the model sees "road edges" on dirt roads → previously treated as
                # lanes and driven at the 50 km/h cruise (2026-11-20 run 18: navigation
                # took a farm track and openpilot drove into a vegetable garden at 28 km/h)
                no_lines = now - self.lane_seen_t > self.sup.no_lines_s
                if self.unmarked or no_lines:
                    a_plan = min(a_plan, max(-1.5, 0.5 * (self.args.unmarked_kph / 3.6 - v)))
                v_trk = self.v_ctl if v > 3.0 else v  # speed compensated for measurement delay (--speed-predict)
                thr, brk = self.speed_tracker.step(float(lp.speeds[0]), a_plan, v_trk, 0.01, a_meas=self.a_meas,
                                                   v_goal=float(lp.speeds[-1]))
                self.v_tgt = self.speed_tracker.v_ref or 0.0
                accel = a_plan
            else:
                thr, brk = self.mapper.pedals(accel, v)
        aeb_mode = ""
        if self.aeb is not None:
            lo = self.sm["radarState"].leadOne
            op_lead = float(lo.dRel) if lo.present else None
            aeb_mode = self.aeb.update(now, v, op_lead) if (active and not self.recovery.active) else ""
            if aeb_mode:
                thr, brk = self.aeb.pedals(thr, brk, v)
        # Stuck detection uses "openpilot wants to accelerate", not
        # throttle size (feed-forward throttle is deliberately small)
        intent = max(thr, self.recovery.cfg.stuck_throttle) if (active and accel > 0.5) else (thr if active else 0.0)
        if aeb_mode or (active and self.speed_tracker.launching):
            intent = 0.0  # launch throttle still ramping up: the car not moving yet is not stuck
        rec = None
        if fresh and (active or self.recovery.active):
            rec = self.recovery.update(now, engaged=True, throttle_cmd=intent, v_est=max(v, self.v_abs), k_target=-curv,
                                       rear=self._rear_obs(), side_hint=self._stuck_side(now))
            self._note_rear_abort()
        elif self.recovery.active:
            self.recovery.reset()  # no frame / cutscene: abort recovery
        if rec is not None:
            self.rec_phase = rec.phase
            self.path_curv = 0.0  # AEB corridor while looking back: the reversing path does not use openpilot's curvature
            if rec.give_up:
                self.gave_up_until = now + self.sup.give_up_pause_s
                rc = self.recovery.cfg
                print(f"[opbridge] stuck recovery gave up ({rc.max_attempts} attempts in {rc.window_s:g} s) -> "
                      f"disengaged for {self.sup.give_up_pause_s:g} s", flush=True)
            self.mapper.reset()
            rec = self._rec_front_guard(rec, now, v)
            self.out = (rec.steer, rec.throttle, rec.brake)
            if self.sender is not None:
                self.sender.send(Pad(buttons=rec.buttons, lx=self._lx(rec.steer), r2=trigger_from_float(rec.throttle),
                                     l2=trigger_from_float(rec.brake)), CMD_AUTOPILOT)
            return
        self.rec_phase = ""
        self.driving = bool(active and self.sender is not None)
        if active:
            self.out = (steer, thr, brk)
            if self.sender is not None:
                self.sender.send(Pad(lx=self._lx(steer), r2=trigger_from_float(thr), l2=trigger_from_float(brk),
                                     rx=self._wake_rx(now)), CMD_AUTOPILOT)
        else:
            self.mapper.reset()
            self.speed_tracker.reset()
            self.out = (0.0, 0.0, 0.0)
            ours = (self.sender is not None and self.args.engage and (self.arm_sw is None or self.arm_sw.armed)
                    and now >= self.gave_up_until and not self.on_foot)
            if ours and now < self.stop_until and v > 0.8:
                # Disengaged while driving because lanes are not visible (or the camera is not behind the car) and there
                # is no route line to follow: brake to a stop (do not let the car coast). Only for a few seconds after
                # disengaging: later "speed" may be an optical-flow error, and pressing L2 at standstill = reverse.
                # Steering: keep the pre-disengage direction and slowly
                # center it (releasing it in a curve shoots straight off)
                steer = self.stop_steer
                self.stop_steer *= 0.97
                self.out = (steer, 0.0, 0.35)
                self.sender.send(Pad(lx=self._lx(steer), l2=trigger_from_float(0.35)), CMD_AUTOPILOT)
            elif ours and self._route_probe(now, v):
                pass  # holding R3 to look back for the route line (_route_probe sends its own commands)
            # Camera > 25° off, or > 12° off (the engage gate threshold) and blocking engage for over 3 s: R3 reset. It
            # used to check only 25°: at 12–25° engage was blocked and no reset
            # fired → nothing moved (2026-11-20 run 20: 24° off, stood still 2 min)
            elif ours and v < 1.5 and now - self.cam_reset_t > self.sup.cam_reset_every_stopped_s and (
                    self._cam_misaligned(now, self.sup.cam_reset_deg_stopped)
                    or (self._cam_misaligned(now, self.sup.cam_gate_deg) and self.engage_block == "Camera not behind the car"
                        and now - self.gate_block_since > self.sup.cam_gate_reset_s)):
                # Camera swung to the side/back (reverse recovery, after a collision): hold R3 for 0.4 s and release;
                # GTA's chase camera jumps back behind the car
                self.cam_reset_t = now
                print(f"[opbridge] camera is {self.arrow[1]:+.0f} deg off the car -> R3 camera reset", flush=True)
                self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)
            elif ours and now - self.cam_reset_t < self.sup.cam_reset_press_s:
                self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)  # hold 0.4 s
            elif (self.sender is not None and self.args.engage and (self.arm_sw is None or self.arm_sw.armed)
                    and self._wake_rx(now)):
                # No output (e.g. treated as "on foot") but the HUD is gone: a
                # cutscene camera only ends on input → send right stick only
                self.sender.send(Pad(rx=self._wake_rx(now)), CMD_AUTOPILOT)
            elif self.sender is not None:
                self.sender.send(Pad(), 0)  # no output: the player (or rpbridge's neutral) takes over

    def _lx(self, u: float) -> int:
        """Steering command (deadzone-0 stick units) -> left-stick value, past the game's deadzone (--game-deadzone)."""
        return stick_from_float(anti_deadzone(u, getattr(self.args, "game_deadzone", 0.0)))

    def _carjack_escape(self, now: float, v: float) -> bool:
        """Stopped (or very slow) with someone at the car door for 0.5 s → drive straight ahead for 1.5 s (do not move
        if a person or car is within 8 m ahead: better dragged out than hitting someone).
        2026-11-27 evening: in the few seconds stopped waiting for openpilot to engage and calibrate camera pitch, the
        owner or a passer-by opened the driver door and Lucia was dragged out and beaten to death (run 61) or the car
        was driven off (run 63); four or five times a night, each time needing a new car."""
        if now < self.escape_until:
            if self.sender is not None:
                self.sender.send(Pad(r2=trigger_from_float(0.9)), CMD_AUTOPILOT)
            self.out = (0.0, 0.9, 0.0)
            return True
        since = self.door_threat_since
        # Must stay at the door for 1 s: passers-by (workers in a construction zone) do not linger that long; a real
        # carjacker crouches at the door pulling it for 1–2 s (2026-11-28 run 70: stuck in a construction zone, a worker
        # walked past the car, it drove off after 0.5 s → two stars)
        if since is None or now - since < 1.0 or now - self.door_threat_t > 0.3 or v > 3.0 or self.on_foot:
            return False
        if now < getattr(self, "gave_up_until", -1e9) + 5.0:
            return False  # just got stuck and recovery gave up: lunging forward would only hit something
        if self._cam_misaligned(now, 35.0):
            return False  # camera not behind the car: the ego box and door band do not line up
        if now - getattr(self, "police_t", -1e9) < 20.0 or getattr(self, "wanted_since", None) is not None:
            # Police nearby or already wanted: whoever walks up is most likely an officer, and driving off = resisting
            # arrest (2026-11-28 run 65: a sheriff walked up to the door
            # to check, the anti-carjack drove off → one star → arrested)
            if now - getattr(self, "_escape_police_t", -1e9) > 10.0:
                self._escape_police_t = now
                print("[opbridge] someone at the car door, but police are around -> staying put", flush=True)
            return False
        o = self.aeb.obs if self.aeb is not None else None
        if o is not None and now - self.aeb.obs_t < 0.5 and o.gap_m < 8.0:
            if now - getattr(self, "_escape_block_t", -1e9) > 5.0:
                self._escape_block_t = now
                print(f"[opbridge] someone at the car door, but {o.name} {o.gap_m:.1f} m ahead -> not driving off",
                      flush=True)
            return False
        self.escape_until = now + 1.5
        self.door_threat_since = None
        if self.recovery.active:
            self.recovery.reset()
        print(f"[opbridge] someone at the car door while stopped ({v * 3.6:.0f} km/h) -> driving off (carjack escape)",
              flush=True)
        return self._carjack_escape(now, v)

    def _rec_front_guard(self, rec, now: float, v: float):
        """The "forward" phase of recovery must also check the forward AEB: it used to check nothing and, lunging
        forward at full lock, knocked down a person walking up (2026-11-27
        run 34: port container yard, a dock worker was hit and a coworker dragged
        Lucia out and beat her to death). The camera must already be back behind the car (R3 looks back while reversing,
        and may not have swung back at the start of the forward phase); a person or car close on the path → release the
        throttle, and brake lightly if still moving (no L2 when stopped: that is reverse)."""
        if rec.phase != "forward" or self.aeb is None or self._cam_misaligned(now, 45.0):
            return rec
        o = self.aeb.obs
        if o is None or now - self.aeb.obs_t > 0.5:
            return rec
        if o.name != "person" and not str(getattr(o, "how", "ground")).startswith("ground"):
            # Cars count only if their ground contact is visible: in recovery, a "car hidden by our roof" estimated from
            # width ratio is mostly our own truck bed (run 35: 10 false blocks)
            return rec
        near = 6.0 if o.name == "person" else 3.0
        if o.gap_m > max(near, 1.5 * max(v, 0.0)):
            return rec
        if not getattr(self, "_rec_guard_said", False) or now - self._rec_guard_t > 5.0:
            self._rec_guard_t = now
            self._rec_guard_said = True
            print(f"[opbridge] {o.name} {o.gap_m:.1f} m ahead during recovery -> not driving forward", flush=True)
        return replace(rec, throttle=0.0, brake=0.4 if v > 0.5 else 0.0)

    def _maybe_on_foot(self, now: float) -> bool:
        """Did we crash off the bike (only with --bike; other vehicles declare on-foot after 1 s and do not need this):
        speed was still ≥ 2.5 m/s within 0.6 s before it started to "look like a person outside the vehicle" (only
        hitting something or being thrown off stops that fast; a normal 3.5 m/s² stop from 2.5 m/s takes over 0.7 s),
        and it has lasted 2 s → latched until the on-foot look ends.
        Stopped, slow riding and normal braking often get the rider seen as on foot (motorcycles go undetected at
        night): none of those count (2026-11-27 runs 38–44: waiting at red lights, parking lots and openpilot's own
        stops were all taken as getting off)."""
        fs = self.foot_since
        tm = time.monotonic()
        hist = self.__dict__.setdefault("_speed_hist", [])
        hist.append((tm, abs(self.v_abs)))
        while hist and tm - hist[0][0] > 5.0:
            hist.pop(0)
        if not self.args.bike or self.on_foot or fs is None:
            self._fall_fs = None
            return False
        if getattr(self, "_fall_fs", None) == fs:
            return True
        if tm - fs > 2.0:
            before = [v for t, v in hist if fs - 0.6 <= t <= fs]
            if before and max(before) >= 2.5:
                self._fall_fs = fs
                return True
        return False

    def _wake_rx(self, now: float) -> int:
        """Minimap (HUD) missing for 5 s or more → nudge the right stick for 0.4 s every 6 s (returns the rx to send,
        0 = none).
        After standing too long GTA6 switches to a cutscene camera with no HUD, and throttle alone does not end it:
        openpilot engaged and sending throttle, and the car still did not move (2026-11-27 runs 11 and 12); filmed from
        the front with the driver visible, it is also taken as "on foot" and no input is sent at all.
        The right stick only turns the camera a bit (while driving, the R3 reset pulls it back; harmless on foot).
        Never in the simulator: it has no cutscene camera and no GTA HUD, so the nudge fired every 6 s, swung the camera
        and the yaw estimate, and openpilot dropped out with excessiveActuation (2026-12-01 simulator test)."""
        if not self.args.drive or self.profile.sim or now - self.hud_seen_t <= 5.0:
            return 0
        if now - getattr(self, "motion_wall_t", -1e9) > 2.0:
            return 0  # no frame at all (stream dropped): not a cutscene, nudging the stick is pointless (2026-11-27 run 47)
        if now - self.idle_wake_t > 6.0:
            self.idle_wake_t = now
            print("[opbridge] HUD hidden for 5 s (idle cinematic camera?) -> nudging the right stick", flush=True)
        return stick_from_float(0.4) if now - self.idle_wake_t < 0.4 else 0

    def _park(self) -> None:
        """Before exiting, brake the car to a stop in place instead of letting it roll away (2026-11-20: released when
        the test timed out, the car rolled onto the grass shoulder, and the next openpilot run started on the grass and
        drove up a hill along it). Only when we are driving: when the
        driver drives (assist on standby) we never brake their car."""
        if self.sender is None or not self.args.drive or not self.driving or self.v_abs < 1.0:
            return
        steer = float(self.out[0])
        t_end = time.monotonic() + min(5.0, 0.8 + self.v_abs / 3.0)
        while time.monotonic() < t_end and self.v_abs >= 0.5:
            steer *= 0.9  # slowly center the steering
            self.sender.send(Pad(lx=self._lx(steer), l2=trigger_from_float(0.6)), CMD_AUTOPILOT)
            time.sleep(0.05)
        print(f"[opbridge] parked before exit (speed {self.v_abs * 3.6:.0f} km/h)", flush=True)
