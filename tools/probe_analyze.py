"""Offline analysis of probe_drive.py recordings: replay the whole perception stack frame by frame, print each module's results, save overlays.

  uv run python tools/probe_analyze.py logs/probe_20261119_094124
  uv run python tools/probe_analyze.py logs/probe_… --start 120 --every 3 \\
      --set perception.cam_height_m=3.2 --set perception.cam_pitch_deg=9.3 --set perception.openpilot_shadow=false
  uv run python tools/probe_analyze.py logs/probe_… --save 150,200,240   # also save overlays of these frames

--set works like drive.py (KEY=VALUE, values in TOML syntax). --minimap selects a different minimap config file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from opgta6.app.config import load_config  # noqa: E402
from opgta6.app.drive import parse_overrides  # noqa: E402
from opgta6.app.perception import PerceptionPipeline  # noqa: E402
from opgta6.protocol import FMT_NV12  # noqa: E402
from opgta6.types import Frame  # noqa: E402


def phase_of(t: int, phases: dict[str, int]) -> str:
    cur = "-"
    for k, v in sorted(phases.items(), key=lambda kv: kv[1]):
        if t >= v:
            cur = k
    return cur


def route_y(mres, x_m: float) -> str:
    """Lateral position (left positive) of the minimap route x_m ahead."""
    r = getattr(mres, "route_xy", None) if mres is not None and getattr(mres, "found", False) else None
    if r is None or len(r) < 2 or r[:, 0].max() < x_m:
        return "  -  "
    i = int(np.argmax(r[:, 0] >= x_m))
    return format(float(r[i, 1]), "+.2f")


def fmt(v, spec: str = "+.3f", none: str = "   -  ") -> str:
    return none if v is None else format(v, spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", type=Path)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--every", type=int, default=1, help="print one line every N frames (perception still runs on every frame so recurrent state stays correct)")
    ap.add_argument("--save", default="", help="frame numbers to save overlays for (comma-separated)")
    ap.add_argument("--out", type=Path, default=None, help="overlay folder (default analyze/ inside the probe folder)")
    ap.add_argument("--no-detector", action="store_true", help="skip YOLO (a bit faster)")
    args = ap.parse_args()

    meta = json.loads((args.probe / "meta.json").read_text())
    W, H = meta["width"], meta["height"]
    phases = meta.get("phases_ns", {})
    t0 = phases.get("drive", 0)
    frames = [json.loads(ln) for ln in (args.probe / "frames.jsonl").read_text().splitlines() if ln.strip()]
    mm = np.memmap(args.probe / "frames.nv12", dtype=np.uint8, mode="r")
    size = W * H * 3 // 2
    ov = parse_overrides(args.set)
    if args.no_detector:
        ov.setdefault("perception", {})["detector"] = False
    cfg = load_config(args.config, ov)
    pipe = PerceptionPipeline(cfg)
    save = {int(x) for x in args.save.split(",") if x.strip()}
    out = args.out or (args.probe / "analyze")
    if save:
        out.mkdir(parents=True, exist_ok=True)

    end = min(len(frames), args.end if args.end is not None else len(frames))
    print(" idx  phase     t(s)  v_flow  v_op   op_k     op_lanes(L,R)  ln_conf ln_off  mm  mm_he   y@5m  y@15m  len  mm_reason        src")
    for i in range(args.start, end):
        rec = frames[i]
        nv12 = np.asarray(mm[i * size:(i + 1) * size]).reshape(H * 3 // 2, W)
        fr = Frame(seq=rec["seq"], t_capture_ns=rec["t_capture_ns"], width=W, height=H, fmt=FMT_NV12, data=nv12,
                   source="probe", frame_index=i, t_source_ns=rec["t_source_ns"])
        plan = pipe.process(fr, None)
        op = pipe.mods["openpilot"].result
        ln = pipe.mods["lanes"].result
        mres = pipe.mods["minimap"].result
        if (i - args.start) % args.every == 0:
            op_ok = op is not None and getattr(op, "valid", False)
            lp = op.lane_line_probs if op_ok else None
            mm_found = bool(getattr(mres, "found", False)) if mres is not None else False
            print(f"{i:4d}  {phase_of(rec['t_source_ns'], phases):8s} {(rec['t_source_ns'] - t0) / 1e9:5.2f}  "
                  f"{fmt(plan.debug.get('v_flow'), '5.2f', '  -  ')}  {fmt(plan.debug.get('v_op'), '5.2f', '  -  ')}  "
                  f"{fmt(op.desired_curvature if op_ok else None, '+.4f', '   -   ')}  "
                  f"{'%.2f,%.2f' % (lp[1], lp[2]) if lp is not None else '   -    '}      "
                  f"{fmt(getattr(ln, 'confidence', None) if ln is not None else None, '.2f', '  - ')}  "
                  f"{fmt(getattr(ln, 'lateral_offset_m', None) if ln is not None else None, '+.2f', '  -  ')}  "
                  f"{'Y' if mm_found else 'n'}  {fmt(getattr(mres, 'heading_err_rad', None) if mm_found else None, '+.3f', '  -   ')}  "
                  f"{route_y(mres, 5.0)}  {route_y(mres, 15.0)}  {fmt(getattr(mres, 'route_len_m', None) if mm_found else None, '4.0f', '  - ')}  "
                  f"{(getattr(mres, 'reason', '') or '')[:16]:16s} {plan.debug.get('lat_source')}")
        if i in save:
            img = pipe.draw(fr.bgr().copy(), plan)
            p = out / f"frame_{i:04d}.png"
            cv2.imwrite(str(p), img)
            print(f"      → {p}")
    t = pipe.status_lines()
    print("\n".join(t))


if __name__ == "__main__":
    main()
