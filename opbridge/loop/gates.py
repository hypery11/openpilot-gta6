"""Engage gating: can the car be handed to openpilot right now
(pitch calibrating, camera not behind the car, no lanes visible…).

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

from opbridge.turnassist import route_bearing_deg



class GatesMixin:
    def _red_seen_t(self) -> float:
        """When a red light that can be ours was last seen. Not just behind a turn (the next junction's light), and not at a
        start on a road without a junction in sight (sideroad.py): 26 of 31 false start holds."""
        if self.in_junction or (self.no_side_road and not self.red_hold.driven):
            return -1e9
        return self.red_light_t

    def _pitch_block(self, now: float) -> bool:
        """Virtual camera pitch not yet confirmed: when lane lines are visible, at least one 2 s window must measure
        "the road is flat" before engaging. With no lane lines (no
        samples), pass after 4 s and leave it to the other gates.
        Not once openpilot has driven along a lane with this camera. 2026-12-20, D80: it had, then for 8 s this gate alone kept
        route following, which knows no lights, at the wheel on a straight road, for a correction of 0.3 deg. 44 drives: the only
        thing in the way for 24 s in 8 of them, corrections up to 0.7 deg; the gate is there for errors of about 3 deg."""
        ap = self.ap
        if ap is None or not self.args.vcam_autopitch or ap.state == "converged" or ap.driven:
            return False
        if ap.first_t is not None and now - ap.first_t > 30.0:
            if not ap.gave_up:
                ap.gave_up = True
                print(f"[opbridge] pitch calibration did not settle in 30 s (at {self.packer.src_pitch_deg:.2f} deg); "
                      "engaging anyway, it keeps correcting while driving", flush=True)
            return False
        if ap.state == "correcting":
            return now - ap.step_t < 4.0
        return bool(ap.slopes) and now - ap.t0 < 6.0

    def _engage_block(self, now: float) -> str:
        """While not engaged: why openpilot should not take over now
        (empty string = OK). Only blocks engaging; never disengages."""
        if self._pitch_block(now):
            # ignores --engage-gate: with pitch 3° off the model loses the lane lines as soon as the car moves
            return "Calibrating camera pitch"
        if self._cam_misaligned(now, self.sup.cam_gate_deg):
            # Camera not behind the car (after holding R3 to look back during reverse recovery, or the camera got swung
            # away): openpilot sees the road to the side or behind. Measured 2026-11-20: taking over with the camera
            # facing back, it drove on the rear view for 2–3 s and ran into the grass
            return "Camera not behind the car"
        if self.offroad.active(now):
            # Minimap says off-road (woods, fields, medians): the "lanes" openpilot sees there are bushes and dirt mounds
            # (2026-11-27 runs 1 and 7). Ignores --engage-gate; with
            # navigation, route following drives back to the road after 8 s
            return "Off the road (minimap)"
        if self.args.engage_gate == "off":
            return ""
        if self.lane_deg is None:
            return "No lane ahead"
        if abs(self.lane_deg) > self.args.gate_lane_deg:
            return f"Not aligned with lane ({self.lane_deg:+.0f} deg)"
        if self.route_deg is not None and now - self.route_t < 2.0 and abs(self.route_deg) > self.args.gate_route_deg:
            # Route is behind us (needs a U-turn) but we are in traffic: follow the lane forward and GTA re-routes by
            # itself (as when a person misses a turn); blocking engage leaves only
            # a route-follow K-turn, which crashes in traffic (run 93, drawbridge)
            if not (abs(self.route_deg) > 100.0 and self._in_traffic(now)):
                return f"Route is {self.route_deg:+.0f} deg off"
        return ""

    def _route_elsewhere(self, now: float) -> bool:
        """Route following: the GPS line leads away from the car's heading, so the "lane" openpilot sees is not ours (a crosswalk, the
        road going straight on) and it may not take over yet. Independent of --engage-gate, which is about starting at all.

        2026-12-19 (D26): 42 deg into a right turn openpilot got the car with the line 31 deg to the right and stood there for good.
        In 677 recorded hand-overs route following had to take the car back within 20 s in 43 % of those with the line within
        10 deg, in 65 % of those beyond 30 deg. Unreadable line: no opinion. Behind us in traffic: openpilot drives on and GTA
        finds a new route (see _engage_block)."""
        rx = self.route_xy
        if rx is None or rx[1] is None or now - rx[0] > 1.0:
            return False
        b = route_bearing_deg(rx[1] * self.map_scale.k, self.sup.handover_route_m)
        return b is not None and abs(b) > self.sup.handover_route_deg and not (abs(b) > 100.0 and self._in_traffic(now))

    def _cam_misaligned(self, now: float, deg: float) -> bool:
        """Minimap arrow angle (car heading relative to the camera) above deg: camera not behind the car. Unreadable
        arrow (menu, cutscene) does not count."""
        a = self.arrow
        return a is not None and a[1] is not None and now - a[0] < 1.0 and abs(a[1]) > deg

    def _video_age(self, now: float) -> float:
        """Seconds since the stream delivered a new picture (recordings: always 0)."""
        age = getattr(self.frames, "age_s", None)
        return age(now) if age is not None else 0.0

    def _cam_behind(self, now: float, deg: float) -> bool:
        """Known to be behind the car: the arrow was read in the last second and is within deg. For handing the car over to
        openpilot: there an unreadable arrow must not count as "fine" (2026-12-19, D13: blurred for 5 s while the car stood
        across the road 22-30° off the camera -> "lane found" -> over the double yellow line, head-on with a police car)."""
        return self.profile.sim or (now - self.hud_seen_t < 1.0 and abs(self.arrow_deg) <= deg)

    def _handover_late(self, now: float, v: float, active: bool, human: bool) -> bool:
        """Route following let go (handover_t) and openpilot still does not drive after handover_s while the car moves:
        True once, then the caller takes the car back. A driver at the controls, a standing car or being on foot ends the wait."""
        if self.handover_t is None:
            return False
        if active or human or self.on_foot or v < 1.0:
            self.handover_t = None
            return False
        if now - self.handover_t <= self.sup.handover_s:
            return False
        self.handover_t = None
        return True

    def _engage_block_stable(self, now: float) -> str:
        """The condition must hold continuously for 0.6 s before passing (ignores brief lane-probability blips, e.g. the
        moment an NPC drags us out of the car)."""
        why = self._engage_block(now)
        if why != self.gate_block_why:
            self.gate_block_why, self.gate_block_since = why, now  # how long the same reason has blocked (for the R3 reset)
        if why:
            self.gate_ok_since = None
            return why
        if self.gate_ok_since is None:
            self.gate_ok_since = now
        return "" if now - self.gate_ok_since >= 0.6 else "Waiting for a stable lane"
