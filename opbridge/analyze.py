#!/usr/bin/env python3
"""Acceptance metrics for one opbridge run (logs/opbridge_*/run.jsonl) (report phase 1).

  engage           time to first engagement (target < 5 s, counted from when engagement became possible)
  ego lead share of model "leads" with p > 0.5, x < OPGTA6_LEAD_MIN_X, |y|
                   < 1.2 (= own car taken as lead; radard filters them)
  radar lead < 3m  count of very close leads still in radarState after filtering (upper bound on ego cars slipping through)
  e2e accel        share of model desiredAcceleration ≥ −0.3 (target ≥ 95%; only matters in experimental mode)
  dropped frames   gaps in modelV2 frameId
  curvature corr   per-frame comparison with the original ORT pipeline (op_k in plan.jsonl) during replay
Usage: python3 opbridge/analyze.py [logs/opbridge_xxx ...] (none = latest run)
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAD_MIN_X = 14.25


def _corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 3:
        return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def analyze(d: Path) -> dict:
    R = [json.loads(line) for line in open(d / "run.jsonl")]
    args = json.loads((d / "args.json").read_text()) if (d / "args.json").exists() else {}
    out: dict = {"dir": str(d), "records": len(R), "duration_s": R[-1]["t"] if R else 0.0, "mask": args.get("mask")}
    if not R:
        return out
    t_ready = next((r["t"] for r in R if r["engageable"] or r["active"]), None)
    t_act = next((r["t"] for r in R if r["active"]), None)
    out["engage_s_after_ready"] = None if t_ready is None or t_act is None else round(t_act - t_ready, 2)
    out["engaged_pct"] = round(100 * sum(r["active"] for r in R) / len(R), 1)
    out["events"] = collections.Counter(e for r in R for e in r["events"]).most_common(8)
    lm = [r["lead_m"] for r in R if r.get("lead_m")]
    ego = [x for x in lm if x[3] > 0.5 and x[0] < LEAD_MIN_X and abs(x[1]) < 1.2]
    out["ego_lead_pct"] = round(100 * len(ego) / max(1, len(lm)), 1)
    leads = [r["lead"] for r in R if r.get("lead")]
    out["radar_lead_pct"] = round(100 * len(leads) / len(R), 1)
    out["radar_lead_lt3m"] = sum(1 for x in leads if x[0] < 3.0)
    ma = [r["md_accel"] for r in R]
    out["e2e_accel_ok_pct"] = round(100 * sum(a >= -0.3 for a in ma) / len(ma), 1)
    fr = sorted({r["md_frame"] for r in R if r["md_frame"] > 0})
    # logging 20 Hz, model 20 Hz: an occasional missed log line is not a dropped frame
    gaps = sum(1 for a, b in zip(fr, fr[1:]) if b - a > 1 and b - a < 50)
    out["frame_ids"] = [fr[0], fr[-1]] if fr else None
    out["frame_gap_events"] = gaps
    # lane center offset (at the ego car center, both lane lines confident, speed > 5 m/s, openpilot on)
    cen = [0.5 * (r["ll"][0] + r["ll"][1]) for r in R
           if r.get("ll") and r["active"] and r["v"] > 5.0 and len(r.get("lane_probs") or []) == 4
           and min(r["lane_probs"][1], r["lane_probs"][2]) > 0.3]
    if cen:
        out["lane_center_rms_m"] = round(math.sqrt(sum(c * c for c in cen) / len(cen)), 3)
        out["lane_center_n"] = len(cen)
    out["engaged_s"] = round(sum(1 for r in R if r["active"]) * (R[-1]["t"] / max(1, len(R) - 1)), 1)
    out["recoveries"] = max((r.get("rec_count", 0) for r in R), default=0)
    lp = [r["lane_probs"] for r in R if len(r.get("lane_probs") or []) == 4]
    if lp:
        out["lane_prob_mean"] = [round(sum(p[i] for p in lp) / len(lp), 3) for i in range(4)]

    rp = args.get("replay")
    if rp:
        rpd = Path(rp) if Path(rp).is_absolute() else ROOT / rp
        plan = [json.loads(line) for line in open(rpd / "plan.jsonl")]
        by_frame: dict[int, float] = {}
        for r in R:
            by_frame[r["md_frame"]] = r["md_curv"]
        a, b = [], []
        for i, p in enumerate(plan):
            k = p.get("op_k")
            if k is not None and i in by_frame and math.isfinite(k):
                a.append(by_frame[i])
                b.append(k)
        out["curv_pairs"] = len(a)
        out["curv_corr"] = round(_corr(a, b), 3)
        out["curv_corr_neg"] = round(_corr(a, [-x for x in b]), 3)
    return out


def main() -> None:
    dirs = [Path(x) for x in sys.argv[1:]] or [sorted((ROOT / "logs").glob("opbridge_*"))[-1]]
    for d in dirs:
        res = analyze(d)
        print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
