#!/usr/bin/env python3
"""Score one opbridge closed-loop run against simulator ground truth (logs from run.py --shm opgta6_sim --gt-port 47103).

Usage: python3 opbridge/simeval.py logs/opbridge_XXXX [...]

Output (only engaged frames with speed > 5 m/s):
- Lateral: mean / RMS / p95 of the ground-truth lane offset (left positive,
  relative to the center of our rightmost lane), straights and curves separately
- Model perception vs ground truth: difference between the model's lane center (converted to
  meters) and ground truth → tells whether an offset is "seeing wrong" or "control not keeping up"
- Longitudinal: ground-truth speed error vs set speed, max overspeed;
  speed estimate (optical flow) ratio and error vs ground truth
- Off road, collisions, wrong-way
"""

from __future__ import annotations

import bisect
import json
import math
import statistics as st
import sys
from pathlib import Path

LANE_W = 3.5  # simulator lane width (world.py: in lane when |e| < 1.75)


def load(d: Path) -> tuple[list[dict], list[dict]]:
    R = [json.loads(line) for line in open(d / "run.jsonl")]
    G = [json.loads(line) for line in open(d / "gt.jsonl")]
    return R, G


def join(R: list[dict], G: list[dict], tol: float = 0.08) -> list[tuple[dict, dict]]:
    ts = [g["t_bridge"] for g in G]
    out = []
    for r in R:
        tm = r.get("tm")
        if tm is None:
            continue
        i = bisect.bisect_left(ts, tm)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(G) and (best is None or abs(ts[j] - tm) < abs(ts[best] - tm)):
                best = j
        if best is not None and abs(ts[best] - tm) <= tol:
            out.append((r, G[best]))
    return out


def rms(xs: list[float]) -> float:
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else float("nan")


def p95abs(xs: list[float]) -> float:
    return sorted(abs(x) for x in xs)[int(0.95 * (len(xs) - 1))] if xs else float("nan")


def summarize(d: Path) -> dict:
    R, G = load(d)
    pairs = join(R, G)
    act = [(r, g) for r, g in pairs if r["active"] and g["v"] is not None and g["v"] > 5.0]
    out: dict = {"run": d.name, "joined": len(pairs), "engaged_%": round(100 * sum(r["active"] for r, _ in pairs) / max(1, len(pairs)), 1),
                 "engaged_moving_s": round(len(act) * 0.05, 1)}
    if not act:
        return out
    lat = [g["lat_offset_m"] for _, g in act]
    straight = [g["lat_offset_m"] for _, g in act if abs(g["road_curvature"] or 0) < 1e-3]
    curve = [g["lat_offset_m"] for _, g in act if abs(g["road_curvature"] or 0) >= 1e-3]
    out.update({"lat_mean": round(st.mean(lat), 2), "lat_rms": round(rms(lat), 2), "lat_p95": round(p95abs(lat), 2),
                "lat_rms_straight": round(rms(straight), 2), "lat_rms_curve": round(rms(curve), 2),
                "in_lane_%": round(100 * sum(1 for x in lat if abs(x) < 0.9) / len(lat), 1)})
    # relative to the "nearest lane center" (staying centered after moving to the
    # left lane also counts): lane keeping quality; lane changes counted separately
    lane_e = [x - LANE_W * round(x / LANE_W) for x in lat]
    lane_e_s = [x - LANE_W * round(x / LANE_W) for x in straight]
    k = [round(x / LANE_W) for x in lat]
    out.update({"lane_err_mean": round(st.mean(lane_e), 2), "lane_err_rms": round(rms(lane_e), 2),
                "lane_err_rms_straight": round(rms(lane_e_s), 2),
                "centered_%": round(100 * sum(1 for x in lane_e if abs(x) < 0.5) / len(lane_e), 1),
                "lane_changes": sum(1 for a, b in zip(k, k[1:]) if a != b)})
    # model perception: ll = [left line y, right line y] (openpilot right positive); lane
    # center c relative to the ego car, seen width w → ego offset (left positive) ≈ c·3.5/w
    per, err = [], []
    for r, g in act:
        ll, pr = r.get("ll"), r.get("lane_probs") or []
        if not ll or len(pr) < 3 or min(pr[1], pr[2]) < 0.5:
            continue
        w = ll[1] - ll[0]
        if w < 0.5:
            continue
        m = 0.5 * (ll[0] + ll[1]) * LANE_W / w
        per.append(w)
        err.append(m - g["lat_offset_m"])
    if err:
        out.update({"model_width_m": round(st.median(per), 2), "model_minus_gt_mean": round(st.mean(err), 2),
                    "model_minus_gt_rms": round(rms(err), 2), "model_n": len(err)})
    # longitudinal: with no lead car (ground-truth lead > 60 m or none), ground-truth speed vs set speed
    free = [(r, g) for r, g in act if not g.get("lead") or (g["lead"].get("dist_m") or 999) > 60]
    if free:
        e = [g["v"] - r["v_cruise"] / 3.6 for r, g in free if r["v_cruise"] > 0]
        if e:
            out.update({"spd_err_mean_kph": round(3.6 * st.mean(e), 1), "spd_err_rms_kph": round(3.6 * rms(e), 1),
                        "overspeed_max_kph": round(3.6 * max(e), 1)})
    ve = [(r["v"], g["v"]) for r, g in act if r["v"] is not None]
    if ve:
        out.update({"vest_ratio": round(st.median(a / b for a, b in ve), 3),
                    "vest_err_rms": round(rms([a - b for a, b in ve]), 2)})
    brk = [r for r, _ in act if r["out"][2] > 0]
    out["brake_%"] = round(100 * len(brk) / len(act), 1)
    out.update({"offroad_n": sum(1 for g in G if g["offroad"]), "wrong_side_n": sum(1 for g in G if g["wrong_side"]),
                "collisions": G[-1]["collisions"] if G else None,
                "progress_m": round((G[-1]["progress_m"] or 0) - (G[0]["progress_m"] or 0), 1) if G else None})
    return out


def main() -> None:
    for x in sys.argv[1:]:
        print(json.dumps(summarize(Path(x)), ensure_ascii=False))


if __name__ == "__main__":
    main()
