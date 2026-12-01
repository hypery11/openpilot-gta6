"""Swing GTA's chase camera back behind the car: use the minimap route direction as feedback and nudge the right stick until the route points straight up.

  uv run python tools/align_camera.py
  uv run python tools/align_camera.py --minimap configs/minimap_gta6.json --tol 8

Assumes: the car is parked roughly along the navigation route (route direction ≈ car heading) and the route is visible on the minimap.
After stopping, GTA's chase camera does not swing back behind the car on its own, and the minimap rotates with the camera; engaging with the camera to the side
makes the controller think the route is off to the side and steer hard. Run this before driving (drive.py also refuses to engage when the camera is off-center).
Moves only the right stick and presses no buttons; any input on a controller connected to the Mac aborts.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from opgta6.ipc.shm import FrameRingReader  # noqa: E402
from opgta6.ipc.udp import CommandSender, TelemetryReceiver  # noqa: E402
from opgta6.protocol import CMD_AUTOPILOT, SHM_DEFAULT_NAME, Pad, stick_from_float  # noqa: E402
from opgta6.vision.minimap import MinimapConfig, MinimapRoute  # noqa: E402


def route_angle_deg(bgr: np.ndarray, cfg: MinimapConfig) -> float | None:
    """Direction of the route (the color region nearest the arrow), near to far, relative to screen-up, clockwise positive (degrees)."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = (int(round(cfg.roi[0] * w)), int(round(cfg.roi[1] * h)),
                      int(round(cfg.roi[2] * w)), int(round(cfg.roi[3] * h)))
    roi = bgr[y0:y1, x0:x1]
    mask = MinimapRoute.hsv_mask(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), cfg.hsv_ranges)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ax, ay = cfg.arrow_xy[0] * (x1 - x0), cfg.arrow_xy[1] * (y1 - y0)
    best, bd = None, 1e9
    for k in range(1, n):
        if st[k][4] < 50:
            continue
        ys, xs = np.nonzero(lab == k)
        d = float(np.min(np.hypot(xs - ax, ys - ay)))
        if d < bd:
            best, bd = (xs, ys), d
    if best is None or bd > 0.35 * (y1 - y0):
        return None
    xs, ys = best
    dist = np.hypot(xs - ax, ys - ay)
    if dist.max() - dist.min() < 15:
        return None
    near = dist <= np.percentile(dist, 15)
    far = dist >= np.percentile(dist, 85)
    dx = xs[far].mean() - xs[near].mean()
    dy = ys[far].mean() - ys[near].mean()
    return math.degrees(math.atan2(dx, -dy))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm", default=SHM_DEFAULT_NAME)
    ap.add_argument("--minimap", default="configs/minimap_gta6.json")
    ap.add_argument("--tol", type=float, default=8.0, help="route direction tolerance (degrees)")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--gain", type=float, default=0.004, help="stick amount per degree of error (120 ms pulses)")
    args = ap.parse_args()

    cfg = MinimapConfig.load(Path(__file__).resolve().parents[1] / args.minimap)
    rd = FrameRingReader(args.shm)
    if not rd.open(wait_s=3.0):
        sys.exit("no frames: is rpbridge running?")
    tx = CommandSender(claim="align_camera")
    tr = TelemetryReceiver(takeover=True).start()

    def hold(pad: Pad, sec: float) -> bool:
        t_end = time.monotonic() + sec
        while time.monotonic() < t_end:
            tel, _ = tr.latest()
            if tel is not None and tel.override:
                return False
            tx.send(pad, CMD_AUTOPILOT)
            time.sleep(1 / 60)
        return True

    def measure(n: int = 3) -> float | None:
        vals = []
        t_end = time.monotonic() + 1.0
        while len(vals) < n and time.monotonic() < t_end:
            f = rd.wait(0.1)
            if f is None:
                continue
            a = route_angle_deg(f.bgr(), cfg)
            if a is not None:
                vals.append(a)
        return float(np.median(vals)) if vals else None

    # first send a little left stick to bring the camera back from the idle cinematic view (the front wheels wiggle while stopped)
    hold(Pad(lx=stick_from_float(0.35)), 0.1)
    hold(Pad(lx=stick_from_float(-0.35)), 0.1)
    hold(Pad(), 0.6)
    sign = 1.0  # right stick right -> camera looks right -> minimap rotates counterclockwise -> route angle decreases (verified after the first pulse)
    good = 0
    t0 = time.monotonic()
    prev = measure()
    print(f"route direction {prev if prev is None else round(prev, 1)}°")
    while time.monotonic() - t0 < args.timeout:
        if prev is None:
            print("minimap route not visible (HUD hidden?) -> wake the camera again")
            hold(Pad(lx=stick_from_float(0.35)), 0.1)
            hold(Pad(), 0.5)
            prev = measure()
            continue
        if abs(prev) <= args.tol:
            good += 1
            if good >= 2:
                print(f"aligned: route direction {prev:+.1f}°")
                break
            hold(Pad(), 0.3)
            prev = measure()
            continue
        good = 0
        amt = float(np.clip(args.gain * abs(prev) + 0.25, 0.25, 0.8)) * (1 if prev > 0 else -1) * sign
        if not hold(Pad(rx=stick_from_float(amt)), 0.12):
            print("human takeover -> abort")
            break
        hold(Pad(), 0.35)  # wait for the camera to respond (loop latency about 0.2 s)
        cur = measure()
        if cur is not None:
            print(f"right stick {amt:+.2f} -> route direction {prev:+.1f}° -> {cur:+.1f}°")
            # flip the first time the direction proves wrong (error grows with the same sign)
            if abs(cur) > abs(prev) + 2 and np.sign(cur) == np.sign(prev):
                sign = -sign
                print("direction reversed, flipping")
        prev = cur
    else:
        print("timeout: not aligned")
    tr.stop()
    rd.close()


if __name__ == "__main__":
    main()
