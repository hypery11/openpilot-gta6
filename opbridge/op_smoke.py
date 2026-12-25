#!/usr/bin/env python3
"""Smoke test before openpilot starts (runs in openpilot's venv; called by launch_op.sh).

Our patches (0002, 0007, 0008...) change plannerd / radard runtime code: a misspelled field name only blows up when
update() actually runs, and openpilot's manager does not restart crashed processes → all you see is "processNotRunning"
(2026-11-20: leadOne.status did not exist, plannerd died right at startup). This runs
every patched path once with real cereal messages and refuses to start on failure.
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    os.environ.setdefault("OPGTA6_E2E_LONG", "3")
    import openpilot.cereal.messaging as messaging
    from opendbc.car import structs
    from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner

    cp = structs.CarParams()
    cp.openpilotLongitudinalControl = True
    cp.longitudinalActuatorDelay = 0.2
    planner = LongitudinalPlanner(cp)
    sm = {s: getattr(messaging.new_message(s), s)
          for s in ("carState", "controlsState", "radarState", "modelV2", "selfdriveState", "vehicleParameters")}
    # modeld always publishes 3 leads; openpilot 1.0's lead MPC reads leadsV3[0] and [1] on every update
    for lead in sm["modelV2"].init("leadsV3", 3):
        lead.a = [0.0] * 6
    for _ in range(3):
        planner.update(sm)
    # with a vision lead (1.0 blends the model's predicted lead acceleration into the radar track)
    lead = sm["radarState"].leadOne
    lead.present, lead.modelProb, lead.dRel, lead.vLead = True, 0.9, 30.0, 10.0
    for _ in range(3):
        planner.update(sm)
    # radard lead veto (patch 0007)
    from openpilot.selfdrive.controls.lib.opgta6_veto import lead_veto_max_x

    lead_veto_max_x()
    print("[op_smoke] patched planner / veto paths run OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"[op_smoke] FAILED: {e!r} -> not starting openpilot (fix the patch first)", file=sys.stderr)
        sys.exit(1)
