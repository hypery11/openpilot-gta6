#!/usr/bin/env python3
"""Write openpilot params (run inside openpilot's venv): terms,
enable toggles, openpilot longitudinal, and chase camera calibration.

Pre-writes a valid CalibrationParams the way openpilot/tools/sim does, but with measured rpy:
the GTA6 chase camera points down about 9.3° (horizon at y ≈ 315 in the 1080p frame, 70° horizontal FOV).
Sign verified: rpyCalib pitch +9.3° → horizon at y = 379.5 in the 1208 buffer (= 315 + 64).
"""

from __future__ import annotations

import argparse
import math

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.selfdrive.test.helpers import set_params_enabled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pitch-deg", type=float, default=9.3)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    args = ap.parse_args()

    set_params_enabled()
    params = Params()
    msg = messaging.new_message("extrinsicsCalibration")
    msg.extrinsicsCalibration.validBlocks = 20
    msg.extrinsicsCalibration.rpyCalib = [0.0, math.radians(args.pitch_deg), math.radians(args.yaw_deg)]
    params.put("CalibrationParams", msg.to_bytes(), block=True)
    params.put_bool("AlphaLongitudinalEnabled", True, block=True)
    params.put_bool("IsMetric", True, block=True)  # cruise speed buttons step 1 km/h per press
    # excessiveActuation writes a persistent offroad alert that blocks the next
    # drive; this is the same as pressing "Acknowledge" in the openpilot UI.
    # During replay (open loop) the recorded car ignores openpilot's commands, so
    # hard braking triggers it; acknowledge it before every start and print it.
    ea = params.get("Offroad_ExcessiveActuation")
    if ea is not None:
        print(f"[params] WARNING: clearing latched Offroad_ExcessiveActuation alert: {ea!r}")
        params.remove("Offroad_ExcessiveActuation")
    print(f"[params] calibration pitch {args.pitch_deg:.2f} deg, yaw {args.yaw_deg:.2f} deg; openpilot longitudinal on")


if __name__ == "__main__":
    main()
