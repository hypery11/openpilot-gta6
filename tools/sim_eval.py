"""Run the full driving stack in the simulator and score it (no PS5 needed).

  uv run python tools/sim_eval.py --seconds 90 --lateral minimap
  uv run python tools/sim_eval.py --seconds 90 --lateral lanes --set longitudinal.v_cruise=16
Starts opgta6.sim and opgta6.app.drive in the background (--auto-engage, no window, separate shared memory and ports),
collects the simulator's ground truth, and reports: distance driven, lane-center error, seconds off the road, collisions, mean speed, share of time self-driving.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--lateral", default="minimap", choices=["auto", "minimap", "lanes", "openpilot"])
    ap.add_argument("--camera", default="chase", choices=["chase", "hood"])
    ap.add_argument("--npc", type=int, default=0)
    ap.add_argument("--input-delay-ms", type=float, default=100)
    ap.add_argument("--pipeline-delay-ms", type=float, default=60)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--set", action="append", default=[], help="--set passed to opgta6.app.drive")
    ap.add_argument("--base-port", type=int, default=47400)
    ap.add_argument("--show-logs", action="store_true")
    args = ap.parse_args()

    shm = f"opgta6_eval{args.base_port}"
    cmd_p, tel_p, gt_p = args.base_port + 1, args.base_port + 2, args.base_port + 3
    gt = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    gt.bind(("127.0.0.1", gt_p))
    gt.settimeout(0.5)
    py = [sys.executable]
    sim_cmd = py + ["-m", "opgta6.sim", "--shm", shm, "--cmd-port", str(cmd_p), "--telem-port", str(tel_p),
                    "--gt-port", str(gt_p), "--npc", str(args.npc), "--camera", args.camera,
                    "--input-delay-ms", str(args.input_delay_ms), "--pipeline-delay-ms", str(args.pipeline_delay_ms),
                    "--duration", str(args.seconds + 20), "--start-s", str(args.start_s), "--quiet"]
    sets = [f'bridge.shm="{shm}"', f"bridge.cmd_port={cmd_p}", f"bridge.telem_port={tel_p}",
            f'perception.lateral_source="{args.lateral}"', "ui.web_port=0"]
    if args.lateral != "openpilot":
        sets.append("perception.openpilot_shadow=true")
    if args.camera == "hood":
        sets += ["perception.cam_height_m=1.2", "perception.cam_pitch_deg=0.0", "perception.cam_x_m=2.3",
                 "perception.cam_hfov_deg=60.0"]
    drive_cmd = py + ["-m", "opgta6.app.drive", "--source", "sim", "--no-window", "--auto-engage", "--record"]
    rec_root = ROOT / "logs" / f"sim_eval_{args.base_port}"
    rec_root.mkdir(parents=True, exist_ok=True)
    sets += ["record.video=false", f'record.dir="{rec_root}"']
    before = set(rec_root.glob("drive_*"))
    for s in sets + args.set:
        drive_cmd += ["--set", s]
    out = None if args.show_logs else subprocess.DEVNULL
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    sim = subprocess.Popen(sim_cmd, cwd=ROOT, stdout=out, stderr=out, env=env)
    time.sleep(2.0)
    drv = subprocess.Popen(drive_cmd, cwd=ROOT, stdout=out, stderr=out, env=env)
    rows = []
    t_end = time.monotonic() + args.seconds + 8.0  # the first 8 seconds are for model loading and warm-up
    try:
        while time.monotonic() < t_end:
            try:
                data, _ = gt.recvfrom(65536)
            except socket.timeout:
                if sim.poll() is not None:
                    break
                continue
            try:
                rows.append(json.loads(data))
            except json.JSONDecodeError:
                pass
    finally:
        for p in (drv, sim):
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p in (drv, sim):
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
        gt.close()
    ap_rows = [r for r in rows if (r.get("bridge") or {}).get("ap")]
    if not rows:
        print("no ground truth received from the simulator (did it start? add --show-logs to see its output)")
        return
    if not ap_rows:
        print("self-driving never engaged (add --show-logs to see drive's output: did perception load, did the bridge connect)")
        return
    lat = [abs(r["lat_offset_m"]) for r in ap_rows if r.get("lat_offset_m") is not None]
    speeds = [r["v"] for r in ap_rows]
    dist = ap_rows[-1]["odometer_m"] - ap_rows[0]["odometer_m"]
    res = {
        "lateral": args.lateral, "camera": args.camera, "seconds_ap": round(ap_rows[-1]["sim_t"] - ap_rows[0]["sim_t"], 1),
        "ap_fraction": round(len(ap_rows) / len(rows), 3), "distance_m": round(dist, 1),
        "mean_speed_kmh": round(3.6 * sum(speeds) / len(speeds), 1),
        "lat_err_mean_m": round(sum(lat) / len(lat), 3) if lat else None,
        "lat_err_rms_m": round(math.sqrt(sum(x * x for x in lat) / len(lat)), 3) if lat else None,
        "lat_err_max_m": round(max(lat), 3) if lat else None,
        "in_lane_frac": round(sum(1 for x in lat if x < 1.0) / len(lat), 3) if lat else None,
        "offroad_s": ap_rows[-1].get("offroad_s"), "collisions": ap_rows[-1].get("collisions"),
        "overrides": sum(1 for r in ap_rows if (r.get("bridge") or {}).get("override")),
    }
    # speed estimate quality: v_est logged by drive aligned with the simulator ground truth
    new_dirs = sorted(set(rec_root.glob("drive_*")) - before)
    if new_dirs:
        import numpy as np

        ctl = [json.loads(x) for x in open(new_dirs[-1] / "control.jsonl") if x.strip()]
        t_gt = np.array([r["t_ns"] / 1e9 for r in rows if r.get("t_ns")])
        v_gt = np.array([r["v"] for r in rows if r.get("t_ns")])
        pairs = [(c["v_est"], float(np.interp(c["t"], t_gt, v_gt))) for c in ctl
                 if c.get("v_est") is not None and c["state"] == "enabled"]
        good = [(e, g) for e, g in pairs if g > 3.0]
        if good:
            e, g = np.array(good).T
            res["v_est_ratio_median"] = round(float(np.median(g / np.maximum(e, 0.1))), 3)
            res["v_est_abs_err_median"] = round(float(np.median(np.abs(e - g))), 2)
            res["record_dir"] = str(new_dirs[-1].relative_to(ROOT))
        with open(new_dirs[-1] / "gt.jsonl", "w") as fh:  # save the ground truth for later analysis
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    outp = ROOT / "logs" / time.strftime(f"sim_eval_%Y%m%d_%H%M%S_{args.lateral}.json")
    outp.parent.mkdir(exist_ok=True)
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
