#!/usr/bin/env python3
"""虛擬相機 A/B：同一段錄影用不同的視角設定 → openpilot 大模型（離線、和 modeld 同一個 pkl）→ 指標。

openpilot 唯一的視覺輸入就是虛擬相機，所以每個視角改動都先在錄影上量過再上線。

  uv run python tools/vcam_ab.py logs/opbridge_20261120_174225 --start 0 --frames 1200 --cond base x=3 x=5 bb

條件（用 + 組合，例如 x=5+bb）：
  base      現行設定：x_m 1.0、偏航補償（箭頭角從畫面重讀）
  x=<m>     虛擬相機放在車身中心前 <m> 公尺
  noyaw     不做偏航補償
  bb        車輛直立平面（YOLO 框 → 豎在接地距離的平面，不再被地面投影壓扁）
指標：
  lane_p     兩條自車車道線機率平均（高 = 好）
  lane_w     20 m 處車道寬中位數（m；GTA 一般 3.3–3.8）
  jitter     2 s 處路徑橫向位置的逐張變化中位數（m；小 = 穩）
  phantom    前方 25 m、±2.5 m 內 YOLO 完全沒看到車，模型卻報正前方（|y| < 1.5 m）5–25 m 有前車（prob > 0.5）的比例
  recall     YOLO 看到本車道（|橫向| < 1 m）3–30 m 有車時，模型前車距離吻合（±max(5 m, 50%)）的比例
  head_bias  車道角度對箭頭角的斜率（0 = 沒被鏡頭落後帶偏）
  lead_scale 模型前車距離 ÷ YOLO 估的距離（中位數；1 = 尺度一致）
  h_est      模型自己估的相機離地高度中位數（m；和虛擬相機高度一致 = 幾何自洽）
條件 h=<m>：虛擬相機離地高度（現行 1.5 m）
GPU：模型每張約 30–40 ms；openpilot 接合中（最新 run.jsonl active）就暫停（--no-guard 略過）。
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
        elif part == "bb":
            out["bb"] = True
        elif part.startswith("h="):
            out["h_m"] = float(part[2:])
        else:
            raise SystemExit(f"[vcam_ab] unknown condition part '{part}'")
    return out


def first_pass(drive: Path, start: int, n: int, rows, tms, meta, nearest, profile) -> list[dict]:
    """錄影的每一張：YOLO（原始追尾畫面）→ 路徑上最近的車（AEB 的同一套）＋全部車輛框（billboard 用）、箭頭角。"""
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
        # 參考答案：全部車輛的 (間距, 橫向)（AEB 的距離估計，走廊放寬到 ±10 m 才不會先被濾掉）
        allv = [(o.gap_m, o.lat_m) for o in obstacles(dets, ego, cam, wide) if o.name in ("car", "truck", "bus")]
        near_any = any(g < 25.0 and abs(lat) < 2.5 for g, lat in allv)  # 前方 25 m、±2.5 m 內有任何車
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
    from openpilot.selfdrive.modeld.constants import ModelConstants

    X_IDXS, T_IDXS = np.array(ModelConstants.X_IDXS), np.array(ModelConstants.T_IDXS)
    r0 = seg[0]["row"]
    chase = dataclasses.replace(profile.chase(), pitch_deg=seg[0]["pitch"])
    vspec = VCamSpec(x_m=cond["x_m"], height_m=cond["h_m"] or profile.vcam.height_m, pitch_deg=profile.vcam.pitch_deg)
    vc = VirtualCamera(chase, vspec, ego_boxes=profile.ego_boxes, temporal=True,
                       ego_rect=tuple(r0["ego_rect"]) if r0.get("ego_rect") else None)
    front_m = 1.65 + 1.0  # OPGTA6_RADAR_TO_CAMERA（x_m = 1 時）＝ 車頭在車身中心前 2.65 m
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
        if abs(s["pitch"] - vc.src_pitch_deg) > 1e-6:
            vc.set_src_pitch(s["pitch"], background=False)
        if r.get("ego_rect") and tuple(r["ego_rect"]) != vc.ego_rect_wanted:
            vc.set_ego_rect(tuple(r["ego_rect"]), background=False)
        dt = 0.0 if last_t is None else min(0.2, max(0.0, s["t"] - last_t))
        last_t = s["t"]
        if cond["yaw"]:  # 同 run.py _vcam_yaw：指數平滑、讀不到或 > 25° 就回到 0
            a = s["arrow"]
            vyaw = vyaw * 0.7 if a is None or abs(a) > 25.0 else vyaw + 0.5 * (a - vyaw)
        boxes = vc.billboard_boxes(s["dets"], s["ego"], bgr.shape[1], bgr.shape[0]) if cond["bb"] else None
        packed = vc.pack(replay.bgr_to_nv12(bgr), (s["v"] * dt, s["yaw"] * dt) if dt > 0 else None,
                         (vyaw if abs(vyaw) >= 0.5 else 0.0) if cond["yaw"] else 0.0, billboards=boxes)
        fr = np.frombuffer(packed, dtype=np.uint8, count=model.frame_copy_size)
        inputs = {"desire_pulse": np.zeros(replay.DESIRE_LEN, dtype=np.float32),
                  "traffic_convention": np.array([1.0, 0.0], dtype=np.float32),
                  "action_t": np.array([lat_t, long_t], dtype=np.float32)}
        raw = model.run({"img": fr, "big_img": fr}, {"img": M_main, "big_img": M_extra}, inputs)
        p = parser.parse_outputs({kk: raw[np.newaxis, v] for kk, v in model.output_slices.items()})
        lp = p["lane_lines_prob"][0, 1::2]
        ll = p["lane_lines"][0]  # (4, 33, 2)：y、z（openpilot 座標：y 右正）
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
