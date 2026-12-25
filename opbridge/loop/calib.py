"""Online calibration: virtual camera pitch (the road slope the model sees), steering delay and gain identification.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import math
import numpy as np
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
