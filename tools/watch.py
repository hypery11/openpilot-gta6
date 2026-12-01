"""Watch a drive: grab a HUD frame from drive.py's web stream every few seconds, tile them into one overview image, and summarize the latest control log.

  uv run python tools/watch.py --seconds 30 --every 5 --out /tmp/watch.png
  uv run python tools/watch.py --seconds 20 --every 4 --port 8080 --stop-on-disengage

Prints: time, state, speed, target speed, steering and source for each frame; at the end, the number of disengagements/recoveries/human overrides in the period.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def grab_jpeg(port: int, timeout: float = 3.0) -> np.ndarray | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream", timeout=timeout) as r:
            buf = b""
            t_end = time.monotonic() + timeout
            while time.monotonic() < t_end:
                chunk = r.read(65536)
                if not chunk:
                    break
                buf += chunk
                s = buf.find(b"\xff\xd8")
                e = buf.find(b"\xff\xd9", s + 2) if s >= 0 else -1
                if s >= 0 and e > s:
                    return cv2.imdecode(np.frombuffer(buf[s:e + 2], np.uint8), cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None
    return None


def last_control(d: Path) -> dict | None:
    p = d / "control.jsonl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 8192))
        lines = f.read().decode(errors="ignore").splitlines()
    for ln in reversed(lines):
        try:
            return json.loads(ln)
        except json.JSONDecodeError:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default=str(ROOT / "logs" / "watch.png"))
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--stop-on-disengage", action="store_true")
    args = ap.parse_args()
    d = max((p for p in (ROOT / "logs").glob("drive_*") if p.is_dir()), key=lambda p: p.stat().st_mtime, default=None)
    tiles = []
    t0 = time.monotonic()
    states = []
    while time.monotonic() - t0 < args.seconds:
        t_shot = time.monotonic()
        img = grab_jpeg(args.port)
        c = last_control(d) if d else None
        el = time.monotonic() - t0
        if img is not None:
            img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f"t+{el:4.1f}s", (480, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(img)
        if c:
            states.append(c["state"])
            print(f"t+{el:5.1f}s {c['state']:13s} v={c['v_est'] if c['v_est'] is None else round(c['v_est'], 1)} "
                  f"v_tgt={c['v_target']:.1f} steer={c['steer']:+.2f} thr={c['throttle']:.2f} brk={c['brake']:.2f} "
                  f"mode={c.get('lat_mode')}", flush=True)
            if args.stop_on_disengage and c["state"] == "disabled" and len(states) > 2 and states[-2] != "disabled":
                break
        time.sleep(max(0.0, args.every - (time.monotonic() - t_shot)))
    if tiles:
        cols = args.cols
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(args.out, np.vstack(rows))
        print(f"overview → {args.out} ({len(tiles)} tiles)")


if __name__ == "__main__":
    main()
