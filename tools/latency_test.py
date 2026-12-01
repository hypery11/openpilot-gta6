"""Loop latency test: send a "camera flick" command and time how long until the image starts changing (command → visible effect).

  uv run python tools/latency_test.py --trials 60
Assumes: rpbridge (or opgta6.sim) is running, the car in GTA is parked, and nothing large moves in the upper part of the screen (find a quiet spot).
Uses the right stick X (game camera rotation) by default, flicking back the other way after each trial.
Results (median, p90, max) are saved to logs/latency_*.json, with a suggested lateral.theta_loop_s for configs.
Note: this time includes the game's own input lag, the game camera's response, Remote Play streaming and decoding;
it is the whole dead time the controller must compensate. Re-measure after changing fps, quality, network or TV settings.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from opgta6.control.mixer import make_pad  # noqa: E402
from opgta6.ipc.udp import CommandSender  # noqa: E402
from opgta6.protocol import CMD_AUTOPILOT, CMD_PORT, SHM_DEFAULT_NAME, Pad  # noqa: E402
from opgta6.sources.remoteplay import ShmSource  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def small_gray(frame, roi) -> np.ndarray:
    g = frame.gray()
    h, w = g.shape
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    return cv2.resize(g[y0:y1, x0:x1], (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm", default=SHM_DEFAULT_NAME)
    ap.add_argument("--cmd-port", type=int, default=CMD_PORT)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--axis", choices=["rx", "lx", "r2"], default="rx", help="rx=camera flick (car parked), lx=steering, r2=throttle")
    ap.add_argument("--amount", type=float, default=0.8)
    ap.add_argument("--pulse-ms", type=float, default=250)
    ap.add_argument("--roi", type=float, nargs=4, default=[0.25, 0.08, 0.75, 0.5], help="detection region x0 y0 x1 y1 (normalized)")
    ap.add_argument("--k", type=float, default=6.0, help="change threshold = baseline noise × k")
    args = ap.parse_args()

    src = ShmSource(args.shm)
    src.start()
    tx = CommandSender(port=args.cmd_port, claim="latency_test")

    def pump(seconds: float, pad: Pad, flags: int = CMD_AUTOPILOT, collect=None):
        """Send pads at 60 Hz for `seconds` while receiving frames; stop early when collect(frame) returns True."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            tx.send(pad, flags)
            f = src.read(timeout_s=1 / 120)
            if f is not None and collect is not None and collect(f):
                return True
            time.sleep(max(0.0, 1 / 60 - 0.001))
        return False

    def axis_pad(sign: float) -> Pad:
        a = args.amount * sign
        if args.axis == "rx":
            return make_pad(0.0, 0.0, 0.0, rx=a)
        if args.axis == "lx":
            return make_pad(a, 0.0, 0.0)
        return make_pad(0.0, max(0.0, a), 0.0)

    print("warm-up: checking for frames…")
    if src.read(timeout_s=3.0) is None:
        print("no frames within 3 s: is rpbridge / opgta6.sim running?")
        return
    results = []
    sign = 1.0
    try:
        for i in range(args.trials):
            # 1) still baseline
            prev = None
            diffs = []

            def baseline(f):
                nonlocal prev
                g = small_gray(f, args.roi)
                if prev is not None:
                    diffs.append(float(np.mean(np.abs(g - prev))))
                prev = g
                return False

            pump(random.uniform(1.2, 2.5), Pad(), CMD_AUTOPILOT, baseline)
            noise = float(np.median(diffs)) if diffs else 1.0
            thresh = max(1.5, noise * args.k)
            # 2) send the pulse and wait for the image to change
            t_send_ns = time.monotonic_ns()
            hit = {}

            def detect(f):
                nonlocal prev
                g = small_gray(f, args.roi)
                if f.t_capture_ns > t_send_ns and prev is not None and float(np.mean(np.abs(g - prev))) > thresh:
                    hit["t"] = f.t_capture_ns
                    return True
                prev = g
                return False

            pump(args.pulse_ms / 1000, axis_pad(sign), CMD_AUTOPILOT, detect)
            if "t" not in hit:
                pump(0.8, Pad(), CMD_AUTOPILOT, detect)
            if "t" in hit:
                ms = (hit["t"] - t_send_ns) / 1e6
                results.append(ms)
                print(f"[{i + 1:3d}/{args.trials}] {ms:6.1f} ms  (noise {noise:.2f}, thresh {thresh:.2f})")
            else:
                print(f"[{i + 1:3d}/{args.trials}]  no change detected (threshold {thresh:.2f})")
            # 3) flick back the other way
            if args.axis == "rx":
                pump(args.pulse_ms / 1000, axis_pad(-sign), CMD_AUTOPILOT)
            pump(0.3, Pad(), CMD_AUTOPILOT)
    finally:
        for _ in range(5):
            tx.send(Pad(), 0)
        src.stop()
    if not results:
        print("no valid measurements")
        return
    a = np.array(results)
    summary = {
        "axis": args.axis, "n": int(a.size), "median_ms": float(np.median(a)), "p10_ms": float(np.percentile(a, 10)),
        "p90_ms": float(np.percentile(a, 90)), "max_ms": float(a.max()), "samples_ms": a.round(1).tolist(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out = ROOT / "logs" / time.strftime("latency_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nmedian {summary['median_ms']:.0f} ms, p90 {summary['p90_ms']:.0f} ms, max {summary['max_ms']:.0f} ms (n={a.size})")
    print(f"suggested setting in configs/local.toml:\n[lateral]\ntheta_loop_s = {summary['median_ms'] / 1000:.3f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
