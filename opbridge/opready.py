"""Is openpilot done with the previous drive?

After the bridge stops, openpilot needs about 5 s to go offroad and 1 s more to end its processes (about 60 s if they ignore SIGINT, see
the end of launch_op.sh). A bridge started before that got no model output at all: modeld stayed connected to the closed video server
(2026-12-19: 41 s of driving with clear lane lines and an empty modelV2; reproduced with pauses of 0, 8 and 18 s).
"""

from __future__ import annotations

import time


def busy_with(sm) -> str:
    """What openpilot is still doing from the previous drive ("" = ready for a new one). sm needs deviceState and managerState."""
    if sm.recv_time["deviceState"] > 0 and sm["deviceState"].started:
        return "has not noticed yet that the previous drive ended"
    if not sm.recv_time["managerState"] > 0:
        return "is still stopping its processes"  # the manager publishes nothing while it waits for them
    if any(p.name == "modeld" and p.running for p in sm["managerState"].processes):
        return "is still stopping the driving model"
    return ""


def wait_until_ready(sm, limit_s: float = 60.0, hear_s: float = 2.0, clock=time.monotonic, say=print) -> bool:
    """Waits until openpilot can start a new drive. False = gave up after limit_s. Returns at once when openpilot is not running."""
    t0, said = clock(), ""
    while True:
        sm.update(100)
        waited = clock() - t0
        if not sm.recv_time["deviceState"] > 0:
            if waited > hear_s:
                return True  # openpilot is not running (yet): nothing left over
            continue
        why = busy_with(sm)
        if not why:
            if said:
                say(f"[opbridge] openpilot is ready ({waited:.0f} s)")
            return True
        if waited > limit_s:
            say(f"[opbridge] WARNING: openpilot {why} after {limit_s:.0f} s. Restart it if there is no model output")
            return False
        if why != said and waited > 1.5:
            said = why
            say(f"[opbridge] openpilot {why}: waiting (usually under 10 s)")
