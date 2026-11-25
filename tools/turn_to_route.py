"""原地附近掉頭／轉向，直到小地圖導航路線指向正前方（用於車頭朝錯方向、目的地在背後時）。

  uv run python tools/turn_to_route.py --dir right
以低速前進＋滿舵轉向，每張畫面量路線方向（tools/align_camera.route_angle_deg）；
路線方向進到 ±tol 度內就回正並輕踩煞車。接在 Mac 上的手把一動就中止。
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
    assert rd.open(wait_s=3.0), "沒有影格"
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
            print("人類接管 → 中止")
            break
        f = rd.wait(0.03)
        if f is not None:
            angle = route_angle_deg(f.bgr(), cfg)
            if angle is not None and abs(angle) <= args.tol:
                good += 1
            else:
                good = 0
        if good >= 3:
            print(f"路線轉到正前方（{angle:+.1f}°）→ 回正、煞車")
            break
        tx.send(Pad(lx=stick_from_float(steer), r2=trigger_from_float(args.throttle)), CMD_AUTOPILOT)
        if time.monotonic() - last_print > 0.5:
            last_print = time.monotonic()
            print(f"{time.monotonic() - t0:4.1f}s 路線方向 {angle if angle is None else round(angle, 1)}")
    for _ in range(int(0.6 * 60)):  # 回正＋輕煞
        tx.send(Pad(l2=trigger_from_float(0.35)), CMD_AUTOPILOT)
        time.sleep(1 / 60)
    for _ in range(10):
        tx.send(Pad(), 0)
        time.sleep(0.01)
    tr.stop()


if __name__ == "__main__":
    main()
