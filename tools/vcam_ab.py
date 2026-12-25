#!/usr/bin/env python3
"""Virtual camera A/B: the same recording with different view settings → the big openpilot model (offline, same pkl as modeld) → metrics.

openpilot's only visual input is the virtual camera, so every view change is measured on recordings before going live.

  uv run python tools/vcam_ab.py logs/opbridge_20261120_174225 --start 0 --frames 1200 --cond base x=3 x=5 bb

Conditions (combine with +, e.g. x=5+bb):
  base      current settings: x_m 1.0, yaw compensation (arrow angle re-read from the image)
  x=<m>     virtual camera <m> meters ahead of the body center
  noyaw     no yaw compensation
  fullyaw   turned by the whole arrow angle (as before 2026-12-20)
  bb        upright vehicle planes (YOLO box → a plane standing at the ground-contact distance, no longer squashed by the ground projection)
Metrics:
  lane_p     mean probability of the two ego lane lines (high = good)
  lane_w     median lane width at 20 m (m; GTA is usually 3.3–3.8)
  jitter     median frame-to-frame change of the path's lateral position at 2 s (m; small = stable)
  phantom    fraction of frames where YOLO sees no car within 25 m ahead and ±2.5 m, yet the model reports a lead car (prob > 0.5) straight ahead (|y| < 1.5 m) at 5–25 m
  recall     when YOLO sees a car in the ego lane (|lateral| < 1 m) at 3–30 m, fraction where the model's lead distance matches (±max(5 m, 50%))
  head_bias  slope of lane angle against arrow angle (0 = not biased by camera lag)
  lead_scale model lead distance ÷ YOLO-estimated distance (median; 1 = consistent scale)
  h_est      median camera height above ground estimated by the model itself (m; equal to the virtual camera height = geometrically consistent)
Condition h=<m>: virtual camera height above ground (currently 1.5 m)
Condition fade=<share>: how fast the filled-in road fades while standing (per frame, currently 0.05; 0 = keep it)
Condition ego=<x0,y0,x1,y1>: hide this part of the picture as if our own car were that big (fractions; a tall pickup is 0.40,0.49,0.61,0.89)
Condition p=<deg>: fixed chase camera pitch instead of the one used during the recording
GPU: the model takes about 30–40 ms per frame; pauses while openpilot is engaged (latest run.jsonl active) (--no-guard skips this).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbridge.opdir import openpilot_dir  # noqa: E402

OP = openpilot_dir()
MODELS = OP / "openpilot/selfdrive/modeld/models"


def _load_replay():
    spec = importlib.util.spec_from_file_location("nav_model_replay", ROOT / "tools/nav_model_replay.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parse_cond(c: str) -> dict:
    out = {"name": c, "x_m": 1.0, "yaw": True, "bb": False, "h_m": None}
    for part in c.split("+"):
        if part == "base":
            continue
        if part.startswith("x="):
            out["x_m"] = float(part[2:])
        elif part == "noyaw":
            out["yaw"] = False
        elif part == "fullyaw":
            out["yaw"] = "full"
        elif part == "bb":
            out["bb"] = True
        elif part.startswith("p="):
            out["pitch"] = float(part[2:])
        elif part.startswith("fade="):
            out["fade"] = float(part[5:])
        elif part.startswith("ego="):
            out["ego"] = tuple(float(q) for q in part[4:].split(","))
        elif part.startswith("h="):
            out["h_m"] = float(part[2:])
        else:
            raise SystemExit(f"[vcam_ab] unknown condition part '{part}'")
    return out


def first_pass(drive: Path, start: int, n: int, rows, tms, meta, nearest, profile) -> list[dict]:
    """Every frame of the recording: YOLO (raw chase-camera image) → nearest car on the path (same code as AEB) + all vehicle boxes (for billboards), arrow angle."""
    import cv2

    from opgta6.vision.detector import ObjectDetector
    from opbridge.aeb import AebConfig, Cam as AebCam, obstacles
    from opbridge.egocar import EgoFinderConfig, pick_ego
    from opbridge.navinstr import arrow_heading

    det = ObjectDetector(conf=0.25)
    cfg, ecfg = AebConfig(), EgoFinderConfig()
    wide = dataclasses.replace(cfg, corridor_m=10.0)
    chase = profile.chase()
    cap = cv2.VideoCapture(str(drive / "frames.mp4"))
    out = []
    for i in range(start + n):
        ok, bgr = cap.read()
        if not ok:
            raise SystemExit(f"[vcam_ab] frames.mp4 ended at frame {i}")
        if i < start:
            continue
        r = nearest(rows, tms, meta[i]["t"])
        h, w = bgr.shape[:2]
        dets = det.detect(bgr)
        ego = pick_ego(dets, w, h, ecfg)
        if ego is None and r.get("ego_rect"):
            x0, y0, x1, y1 = r["ego_rect"]
            ego = (x0 + ecfg.margin_x, y0 + ecfg.margin_top, x1 - ecfg.margin_x, y1 - ecfg.margin_bottom)
        ego = ego or (0.40, 0.52, 0.60, 0.84)
        pitch = float(r.get("src_pitch") or 6.5)
        cam = AebCam(focal=chase.focal * w / chase.width, width=w, height=h, height_m=chase.height_m, pitch_deg=pitch)
        # reference answer: (gap, lateral) of every vehicle (AEB distance estimate; corridor widened to ±10 m so they are not filtered out first)
        allv = [(o.gap_m, o.lat_m) for o in obstacles(dets, ego, cam, wide) if o.name in ("car", "truck", "bus")]
        near_any = any(g < 25.0 and abs(lat) < 2.5 for g, lat in allv)  # any car within 25 m ahead and ±2.5 m
        inlane = [g for g, lat in allv if abs(lat) < 1.0 and 3.0 <= g <= 30.0]
        out.append({"i": i, "t": meta[i]["t"], "v": float(r["v"]), "yaw": float(r["yaw"]), "row": r,
                    "gap": min(inlane) if inlane else None, "free": not near_any,
                    "dets": [(d.name, float(d.conf), tuple(float(q) for q in d.xyxy)) for d in dets],
                    "ego": ego, "pitch": pitch, "arrow": arrow_heading(bgr)})
    return out


def run_condition(model, parser, drive: Path, seg: list[dict], cond: dict, profile, M_main, M_extra, lat_t, long_t,
                  replay, guard: bool) -> list[dict]:
    import cv2

    from opbridge.frames import VCamSpec, VirtualCamera
    from opbridge.navinstr import camera_turn
    from openpilot.selfdrive.modeld.constants import ModelConstants

    X_IDXS, T_IDXS = np.array(ModelConstants.X_IDXS), np.array(ModelConstants.T_IDXS)
    r0 = seg[0]["row"]
    chase = dataclasses.replace(profile.chase(), pitch_deg=seg[0]["pitch"])
    vspec = VCamSpec(x_m=cond["x_m"], height_m=cond["h_m"] or profile.vcam.height_m, pitch_deg=profile.vcam.pitch_deg)
    vc = VirtualCamera(chase, vspec, ego_boxes=profile.ego_boxes, temporal=True,
                       ego_rect=tuple(r0["ego_rect"]) if r0.get("ego_rect") else None)
    if cond.get("fade") is not None:
        vc.fade = cond["fade"]
    yaw_of = (lambda a: a if abs(a) >= 0.5 else 0.0) if cond["yaw"] == "full" else camera_turn
    front_m = 1.65 + 1.0  # OPGTA6_RADAR_TO_CAMERA (at x_m = 1) = the nose is 2.65 m ahead of the body center
    cap = cv2.VideoCapture(str(drive / "frames.mp4"))
    i0 = seg[0]["i"]
    for _ in range(i0):
        cap.grab()
    model.reset()
    rows, last_t, vyaw = [], None, 0.0
    for k, s in enumerate(seg):
        if k % 40 == 0:
            replay.wait_not_engaged(guard)
        ok, bgr = cap.read()
        if not ok:
            break
        r = s["row"]
        if abs((cond.get("pitch") or s["pitch"]) - vc.src_pitch_deg) > 1e-6:
            vc.set_src_pitch(cond.get("pitch") or s["pitch"], background=False)
        rect = cond.get("ego") or (tuple(r["ego_rect"]) if r.get("ego_rect") else None)
        if rect and rect != vc.ego_rect_wanted:
            vc.set_ego_rect(rect, background=False)
        dt = 0.0 if last_t is None else min(0.2, max(0.0, s["t"] - last_t))
        last_t = s["t"]
        if cond["yaw"]:  # same as run.py _vcam_yaw: exponential smoothing, back to 0 when unreadable or > 25°
            a = s["arrow"]
            vyaw = vyaw * 0.7 if a is None or abs(a) > 25.0 else vyaw + 0.5 * (a - vyaw)
        boxes = vc.billboard_boxes(s["dets"], s["ego"], bgr.shape[1], bgr.shape[0]) if cond["bb"] else None
        packed = vc.pack(replay.bgr_to_nv12(bgr), (s["v"] * dt, s["yaw"] * dt) if dt > 0 else None,
                         yaw_of(vyaw) if cond["yaw"] else 0.0, billboards=boxes)
        fr = np.frombuffer(packed, dtype=np.uint8, count=model.frame_copy_size)
        inputs = {"desire_pulse": np.zeros(replay.DESIRE_LEN, dtype=np.float32),
                  "traffic_convention": np.array([1.0, 0.0], dtype=np.float32),
                  "action_t": np.array([lat_t, long_t], dtype=np.float32)}
        raw = model.run({"img": fr, "big_img": fr}, {"img": M_main, "big_img": M_extra}, inputs)
        p = parser.parse_outputs({kk: raw[np.newaxis, v] for kk, v in model.output_slices.items()})
        lp = p["lane_lines_prob"][0, 1::2]
        ll = p["lane_lines"][0]  # (4, 33, 2): y, z (openpilot coordinates: y right positive)
        y1 = np.interp(20.0, X_IDXS, ll[1, :, 0])
        y2 = np.interp(20.0, X_IDXS, ll[2, :, 0])
        head = math.degrees(math.atan2(0.5 * (np.interp(15.0, X_IDXS, ll[1, :, 0]) + np.interp(15.0, X_IDXS, ll[2, :, 0]))
                                       - 0.5 * (np.interp(5.0, X_IDXS, ll[1, :, 0]) + np.interp(5.0, X_IDXS, ll[2, :, 0])), 10.0))
        lead = p["lead"][0, 0]
        plan = p["plan"][0]
        rows.append({"k": k, "v": s["v"], "gap": s["gap"], "free": s["free"], "arrow": s["arrow"],
                     "lead_y": float(lead[0, 1]), "lane_p": float(0.5 * (lp[1] + lp[2])),
                     "h_est": float(p["road_transform"][0, 2]),
                     "lane_w": float(y2 - y1), "head": head, "lead_p": float(p["lead_prob"][0, 0]),
                     "lead_x": float(lead[0, 0]), "y2s": float(np.interp(2.0, T_IDXS, plan[:, 1])),
                     "expect_lead": None if s["gap"] is None else s["gap"] + front_m - cond["x_m"]})
    return rows


def summarize(rows: list[dict]) -> dict:
    lane_p = statistics.fmean(r["lane_p"] for r in rows)
    good = [r for r in rows if r["lane_p"] > 0.4]
    lane_w = statistics.median(r["lane_w"] for r in good) if good else float("nan")
    j = [abs(b["y2s"] - a["y2s"]) for a, b in zip(rows, rows[1:])]
    no_car = [r for r in rows if r["free"]]
    phantom = sum(1 for r in no_car if r["lead_p"] > 0.5 and 5.0 <= r["lead_x"] <= 25.0 and abs(r["lead_y"]) < 1.5) \
        / max(1, len(no_car))
    car = [r for r in rows if r["gap"] is not None]
    hits = [r for r in car if r["lead_p"] > 0.5 and abs(r["lead_x"] - r["expect_lead"]) <= max(5.0, 0.5 * r["expect_lead"])]
    hit = len(hits)
    scale = statistics.median(r["lead_x"] / r["expect_lead"] for r in hits if r["expect_lead"] > 4.0) if hits else float("nan")
    ar = [(r["arrow"], r["head"]) for r in rows if r["arrow"] is not None and r["lane_p"] > 0.4 and r["v"] > 5]
    bias = float(np.polyfit([a for a, _ in ar], [h for _, h in ar], 1)[0]) if len(ar) > 30 else float("nan")
    return {"lane_p": lane_p, "lane_w": lane_w, "jitter": statistics.median(j) if j else float("nan"),
            "phantom": phantom, "n_free": len(no_car), "recall": hit / max(1, len(car)), "n_car": len(car),
            "head_bias": bias, "lead_scale": scale, "h_est": statistics.median(r["h_est"] for r in rows if r["v"] > 3) if any(
                r["v"] > 3 for r in rows) else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drive", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--cond", nargs="+", default=["base", "x=3", "x=5"])
    ap.add_argument("--pkl", type=Path, default=MODELS / "driving_tinygrad.big.pkl")
    ap.add_argument("--warp", type=Path, default=MODELS / "driving_warp_1928x1208_tinygrad.pkl")
    ap.add_argument("--tinygrad", type=Path, default=OP / "tinygrad_repo")
    ap.add_argument("--profile", default="gta-vcam")
    ap.add_argument("--json", type=Path, help="per-frame rows of every condition")
    ap.add_argument("--no-guard", action="store_true")
    args = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.tinygrad))
    sys.path.insert(0, str(OP))
    sys.path.insert(0, str(ROOT))
    replay = _load_replay()
    from opbridge import profiles
    from openpilot.selfdrive.modeld.parse_model_outputs import Parser

    drive = args.drive if args.drive.is_absolute() or args.drive.exists() else ROOT / args.drive
    profile = profiles.get(args.profile)
    meta = replay._read_jsonl(drive / "frames.jsonl")
    rows = [r for r in replay._read_jsonl(drive / "run.jsonl") if "tm" in r]
    tms = np.array([r["tm"] for r in rows])
    n = min(args.frames, len(meta) - args.start)
    t0 = time.perf_counter()
    seg = first_pass(drive, args.start, n, rows, tms, meta, replay._nearest, profile)
    print(f"[vcam_ab] {drive.name} frames {args.start}..{args.start + n - 1}: YOLO pass {time.perf_counter() - t0:.0f} s; "
          f"in-path car (3-30 m) in {sum(1 for s in seg if s['gap'] is not None and 3 <= s['gap'] <= 30)} frames", flush=True)
    replay.wait_not_engaged(not args.no_guard)
    model = replay.NavModelState(args.pkl, args.warp)
    parser = Parser()
    r0 = seg[0]["row"]
    rpy = r0.get("rpy") or [0.0, 0.0, 0.0]
    focal = float(profile.op_env()["OPGTA6_PC_FOCAL"])
    K = np.array([[focal, 0.0, 1928 / 2], [0.0, focal, 1208 / 2], [0.0, 0.0, 1.0]])
    M_main = replay.get_warp_matrix(rpy, K, False).astype(np.float32)
    M_extra = replay.get_warp_matrix(rpy, K, True).astype(np.float32)
    lat_t = float(r0.get("lat_delay") or 1.0) + replay.DT_MDL * 1.5
    long_t = 0.5 + 0.3 + replay.DT_MDL * 1.5
    results = {}
    for c in args.cond:
        cond = parse_cond(c)
        t1 = time.perf_counter()
        results[c] = run_condition(model, parser, drive, seg, cond, profile, M_main, M_extra, lat_t, long_t, replay,
                                   not args.no_guard)
        print(f"[vcam_ab] {c}: {len(results[c])} frames in {time.perf_counter() - t1:.0f} s", flush=True)
    keys = ["lane_p", "lane_w", "jitter", "phantom", "recall", "lead_scale", "head_bias", "h_est"]
    print(f"\n{'condition':14s}" + "".join(f"{k:>11s}" for k in keys) + "   (n_free / n_car)")
    for c, rs in results.items():
        s = summarize(rs)
        print(f"{c:14s}" + "".join(f"{s[k]:11.3f}" for k in keys) + f"   ({s['n_free']} / {s['n_car']})")
    if args.json:
        args.json.write_text(json.dumps({c: rs for c, rs in results.items()}))
        print(f"[vcam_ab] wrote {args.json}")


if __name__ == "__main__":
    main()
