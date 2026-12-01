"""Turn around / turn near the current spot until the minimap navigation route points straight ahead (for when the car faces the wrong way and the destination is behind).

  uv run python tools/turn_to_route.py --dir right
Drives forward slowly at full steering lock and measures the route direction in every frame (tools/align_camera.route_angle_deg);
once the route direction is within ±tol degrees it straightens the wheel and brakes lightly. Any input on a controller connected to the Mac aborts.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from align_camera import route_angle_deg  # noqa: E402
from opgta6.ipc.shm import FrameRingReader  # noqa: E402
from opgta6.ipc.udp import CommandSender, TelemetryReceiver  # noqa: E402
from opgta6.protocol import CMD_AUTOPILOT, Pad, stick_from_float, trigger_from_float  # noqa: E402
from opgta6.vision.minimap import MinimapConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", choices=["left", "right"], default="right")
    ap.add_argument("--throttle", type=float, default=0.22)
    ap.add_argument("--tol", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--minimap", default="configs/minimap_gta6.json")
    args = ap.parse_args()
    cfg = MinimapConfig.load(ROOT / args.minimap)
    rd = FrameRingReader()
    assert rd.open(wait_s=3.0), "no frames"
    tx = CommandSender(claim="turn_to_route")
    tr = TelemetryReceiver(takeover=True).start()
    steer = 1.0 if args.dir == "right" else -1.0
    t0 = time.monotonic()
    last_print = 0.0
    good = 0
    angle = None
    while time.monotonic() - t0 < args.timeout:
        tel, _ = tr.latest()
        if tel is not None and tel.override:
            print("human takeover → abort")
            break
        f = rd.wait(0.03)
        if f is not None:
            angle = route_angle_deg(f.bgr(), cfg)
            if angle is not None and abs(angle) <= args.tol:
                good += 1
            else:
                good = 0
        if good >= 3:
            print(f"route now points straight ahead ({angle:+.1f}°) → straighten, brake")
            break
        tx.send(Pad(lx=stick_from_float(steer), r2=trigger_from_float(args.throttle)), CMD_AUTOPILOT)
        if time.monotonic() - last_print > 0.5:
            last_print = time.monotonic()
            print(f"{time.monotonic() - t0:4.1f}s route direction {angle if angle is None else round(angle, 1)}")
    for _ in range(int(0.6 * 60)):  # straighten + light brake
        tx.send(Pad(l2=trigger_from_float(0.35)), CMD_AUTOPILOT)
        time.sleep(1 / 60)
    for _ in range(10):
        tx.send(Pad(), 0)
        time.sleep(0.01)
    tr.stop()


if __name__ == "__main__":
    main()
