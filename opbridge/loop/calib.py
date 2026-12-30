"""Online calibration: virtual camera pitch (the road slope the model sees), steering delay and gain identification.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import dataclasses
import math
import numpy as np
from opbridge.camheight import WIDTH_K, geometry
from opbridge.profiles import VCAM
from opbridge.routeodo import SpeedScaleCalibrator, save_body, save_own_box, save_scale
from opbridge.steerid import SteerId


class CalibMixin:
    def _lane_slope_deg(self, min_prob: float = 0.3) -> float | None:
        """Slope (degrees) of the ego lane from 10 to 30 m as the
        model sees it; None unless both lane lines are confident."""
        md = self.sm["modelV2"]
        if len(md.laneLines) != 4 or len(md.laneLineProbs) != 4 or min(md.laneLineProbs[1], md.laneLineProbs[2]) < min_prob:
            return None
        z = [float(np.mean([np.interp(xq, list(md.laneLines[i].x), list(md.laneLines[i].z)) for i in (1, 2)]))
             for xq in (10.0, 30.0)]
        return math.degrees(math.atan2(z[1] - z[0], 20.0))

    def _autopitch(self, co, v: float, yaw: float, now: float) -> None:
        """Online pitch calibration of the virtual camera
        (opbridge/autopitch.py): drive the road slope the model sees to zero.

        Sampling conditions (checked here): straight (|yaw rate| ≤ 0.05), both lane lines confident, and the frame really is
        "the chase camera behind the car": player in the car (not on foot; YOLO saw our own car at the center within 2 s),
        the minimap arrow does not say the camera is turned away (> 10°), and not in reverse stuck recovery.
        Otherwise the half-filled window is dropped (2026-11-20: it kept correcting while on foot or riding a bus and went
        from 6.5° to 14° and got stuck; see autopitch.py). Getting
        back in a car → return to the start pitch and recalibrate.
        The odometry residual (ap_res) is only logged, never used for correction.
        With pitch 3° off the model loses the lane lines as soon as the car moves (simulator), so we do not engage while
        correcting (_pitch_block).
        """
        if self.ap is None or self.rec_phase:
            return
        if self.ap_reset_why is not None and self._autopitch_reset(now, self.ap_reset_why):
            self.ap_reset_why = None
        if now < self.ap_skip_until:
            return
        tr = co.trans
        if v is not None and v >= 8.0 and abs(yaw) <= 0.05 and tr[0] >= 5.0:
            cal = self.sm["extrinsicsCalibration"].rpyCalib
            total = -math.atan2(float(tr[2]), float(tr[0])) + (float(cal[1]) if len(cal) == 3 else 0.0)
            self.ap_res, self.ap_res_t = math.degrees(total), now  # logged for comparison only, not used for correction
        if not self.args.vcam_autopitch or v is None or abs(yaw) > 0.05:
            return
        if not self._chase_view(now):
            self.ap.drop()
            return
        slope = self._lane_slope_deg()
        if slope is None:
            return
        old = self.packer.src_pitch_deg
        new = self.ap.add(now, slope, v < 1.0, old)
        if new is not None and self.packer.set_src_pitch(new):
            # frames built from the old table and the model's temporal memory need time to flush
            self.ap_skip_until = now + 1.0
            self.flow_pitch_pending = new  # optical-flow speed uses the same camera: 1° of pitch error → 10–20% speed error
            print(f"[opbridge] virtual camera: chase-cam pitch {old:.2f} -> {new:.2f} deg "
                  f"(model road slope {self.ap.last_slope:+.2f} deg)"
                  + (f"; at the calibration limit {self.ap.lo:.1f}-{self.ap.hi:.1f} deg" if self.ap.at_limit else ""),
                  flush=True)

    def _camera_height(self, now: float, v: float, yaw: float) -> None:
        """Once per model picture: another vehicle, whose chase camera is higher or lower (opbridge/camheight.py)? Then the speed
        scale, the virtual camera and everything measured from the chase picture go over to it."""
        ch = self.cam_height
        if ch is None:
            return
        if self.geo_want is not None and self.packer.set_src_geometry(self.chase_ref.height_m * self.geo_want, self.chase_ref.x_m * self.geo_want):
            self.geo_k, self.geo_want = self.geo_want, None
            self.chase = dataclasses.replace(self.chase, height_m=self.chase_ref.height_m * self.geo_k, x_m=self.chase_ref.x_m * self.geo_k)
            self.ap_skip_until = now + 1.0  # as after a pitch change: the model has to forget the old view
        if ch.done or ch.again:
            self._remember_own_box()  # at once: started with the height alone, openpilot has a tall car's roof and tailgate ahead of it
        if ch.done:
            return
        if self.rec_phase or self.on_foot or not self._chase_view(now):
            return
        md = self.sm["modelV2"]
        if len(md.laneLines) != 4 or len(md.laneLineProbs) != 4:
            return
        left, right = md.laneLines[1], md.laneLines[2]
        width = float(np.mean([np.interp(xq, list(right.x), list(right.y)) - np.interp(xq, list(left.x), list(left.y)) for xq in (10.0, 30.0)]))
        # the width depends on how high the virtual camera really is: back to the geometry camheight.WIDTH_K was measured in
        width *= self.packer.vc.height_m / VCAM.height_m / self.geo_k
        s = ch.see(now, width, float(min(md.laneLineProbs[1], md.laneLineProbs[2])), v, yaw)
        keep = not self.profile.sim  # the simulator's camera changes from run to run: every run starts from its configuration
        if (ch.done or s is not None) and ch.body_now is not None and keep:
            ch.body = ch.body_now
            save_body(ch.body, self.profile.name)
        if s is None:
            return
        with self.lock:
            old, self.speed_scale = self.speed_scale, s
            if self.calib is not None:
                self.calib = SpeedScaleCalibrator(s, self.calib.cfg)
        if keep:
            save_scale(s, self.profile.name)
            if ch.again == 1:  # later changes correct the height of the same vehicle (D413 ended in between: D414 stood 60 s behind its own tailgate)
                save_own_box(None, self.profile.name)  # the other vehicle's; this one's follows when it is measured
                self.own_box_saved = None
        k = geometry(s, self.profile.ref_scale)
        self.geo_want = k if k != self.geo_k else None
        if ch.again == 1:
            self.gain_adapt_reset = True
        print(f"[opbridge] this vehicle's chase camera is {s * self.chase_ref.height_m:.1f} m high (lanes look {WIDTH_K / s:.2f} m wide in the default geometry): "
              f"speed scale {old:.2f} -> {s:.2f}" + (f", picture for openpilot x{k:.2f}" if self.geo_want else ""), flush=True)

    def _remember_own_box(self) -> None:
        """Keep the measured place of our own car in the chase picture for the next start. 2026-12-28 (D378): the pickup's camera height
        was remembered, its roof was not: until it was measured again openpilot saw it as a car 7 m ahead and stopped."""
        ef, box = self.ego_finder, self.packer.ego_rect_wanted
        if self.profile.sim or ef is None or box is None or ef.n_seen < 15 or box == self.own_box_saved:
            return
        self.own_box_saved = box
        save_own_box((*box, self.mask_margin_top), self.profile.name)

    def _autopitch_reset(self, now: float, why: str) -> bool:
        """Reset pitch to its start value and recalibrate (car
        change). False if the table is still rebuilding (retry later)."""
        p0 = self.ap.p0
        if abs(self.packer.src_pitch_deg - p0) > 0.01:
            if not self.packer.set_src_pitch(p0):
                return False
            self.ap_skip_until = now + 1.0
            self.flow_pitch_pending = p0
        self.ap.reset()
        print(f"[opbridge] virtual camera: chase-cam pitch reset to {p0:.2f} deg ({why}); recalibrating", flush=True)
        return True

    def _learn_steering(self, now: float, st: float, yaw_rate: float | None, v: float) -> None:
        """Route-follow stick commands + measured yaw rate → online ID of this car's steering delay and gain, applied to
        route following (opbridge/steerid.py)."""
        if self.steer_id_reset:
            self.steer_id_reset = False
            self.steer_id = SteerId(self.settings["steer_id"])
            self.steer_id_said = None
            # Car change: the learned delay/gain go back to the profile (or code default) values
            self.follower.cfg.predict_s = self.settings.configured("follow", "predict_s")
            self.follower.cfg.plant_gain = self.settings.configured("follow", "plant_gain")
        sid = self.steer_id
        sid.add(now, self.follower.effect(st), yaw_rate, v)
        if not sid.update(now) or sid.lag is None:
            return
        if sid.cfg.apply:
            self.follower.cfg.predict_s, self.follower.cfg.plant_gain = sid.lag, sid.gain
        said = self.steer_id_said
        if said is None or abs(sid.lag - said[0]) > 0.15 or abs(sid.gain - said[1]) > 0.1 * said[1]:
            self.steer_id_said = (sid.lag, sid.gain)
            print(f"[opbridge] steering response of this vehicle: delay {sid.lag:.2f} s, gain {sid.gain:.2f} "
                  f"(corr {sid.corr:.2f}, {'learned while following the route' if sid.cfg.apply else 'of the camera, not used'})", flush=True)
