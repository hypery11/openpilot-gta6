"""Stuck recovery inputs: which side the obstacle is on, rear AEB while looking back.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import math


class StuckMixin:
    def _stuck_side(self, now: float) -> float | None:
        """Which way stuck recovery steers around (StuckRecovery
        side_hint): opposite the obstacle recently seen close ahead."""
        return self.aeb.stuck_side(now) if self.aeb is not None else None

    def _rear_obs(self) -> tuple[float, float] | None:
        """Rear AEB input: recovery holds R3 (camera looks back) from the braking phase on, so the "nearest obstacle on
        the path" computed by the YOLO thread is then a car or person on the reversing path (detection time, distance
        from the rear in m; none = inf). StuckRecovery only uses detections after R3 was pressed."""
        if self.aeb is None or not self.recovery.active:
            return None
        o = self.aeb.obs
        # Has the camera actually turned behind the car: minimap arrow (car heading relative to camera) above 120°.
        # Measured: it takes 0.7–0.85 s after pressing R3 to swing around
        a = self.arrow
        if a is not None and a[1] is not None and abs(a[1]) > 120.0:
            if self.look_back_t is None:
                self.look_back_t = a[0]
        else:
            self.look_back_t = None
        return (self.aeb.obs_t, o.gap_m if o is not None else math.inf, self.look_back_t)

    def _note_rear_abort(self) -> None:
        n = self.recovery.rear_aborts
        if n > self.rear_aborts_seen:
            self.rear_aborts_seen = n
            o = self.aeb.obs if self.aeb is not None else None
            what = f"{o.name} {o.gap_m:.1f} m" if o is not None else "an obstacle"
            print(f"[opbridge] {what} behind the car -> not reversing ({self.recovery.phase})", flush=True)
