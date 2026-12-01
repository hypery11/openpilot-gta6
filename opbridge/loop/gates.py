"""Engage gating: can the car be handed to openpilot right now
(pitch calibrating, camera not behind the car, no lanes visible…).

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations



class GatesMixin:
    def _pitch_block(self, now: float) -> bool:
        """Virtual camera pitch not yet confirmed: when lane lines are visible, at least one 2 s window must measure
        "the road is flat" before engaging. With no lane lines (no
        samples), pass after 4 s and leave it to the other gates."""
        ap = self.ap
        if ap is None or not self.args.vcam_autopitch or ap.state == "converged":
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

    def _cam_misaligned(self, now: float, deg: float) -> bool:
        """Minimap arrow angle (car heading relative to the camera) above deg: camera not behind the car. Unreadable
        arrow (menu, cutscene) does not count."""
        a = self.arrow
        return a is not None and a[1] is not None and now - a[0] < 1.0 and abs(a[1]) > deg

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
