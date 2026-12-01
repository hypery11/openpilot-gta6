#!/usr/bin/env python3
"""Compare model outputs across several replays (same recording, different
settings): ego car mistaken for a lead car, e2e longitudinal, lane line confidence.

Usage: python3 opbridge/ab.py logs/opbridge_A logs/opbridge_B ... (each one is the log of one run.py --replay)
Only frames with speed > 3 m/s count (when stopped, the model saying "stop" is correct).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LEAD_MIN_X = 14.25


def summarize(d: Path) -> dict:
    R = [json.loads(line) for line in open(d / "run.jsonl")]
    args = json.loads((d / "args.json").read_text())
    mv = [r for r in R if r["v"] > 3.0 and r.get("lead_m") is not None]
    n = max(1, len(mv))
    ego = sum(1 for r in mv if r["lead_m"][3] > 0.5 and r["lead_m"][0] < LEAD_MIN_X and abs(r["lead_m"][1]) < 1.2)
    acc_ok = sum(1 for r in mv if r["md_accel"] >= -0.3)
    stop = sum(1 for r in mv if r["md_stop"])
    lp = [r["lane_probs"] for r in mv if len(r.get("lane_probs") or []) == 4]
    lane12 = sum(p[1] + p[2] for p in lp) / max(1, 2 * len(lp))
    leadx = sorted(r["lead_m"][0] for r in mv if r["lead_m"][3] > 0.5)
    st = [r for r in R if r["v"] < 0.5 and r["md_frame"] > 40]
    still_stop = sum(1 for r in st if r["md_stop"] or r["md_accel"] < -0.3)
    still_ego = sum(1 for r in st if r.get("lead_m") and r["lead_m"][3] > 0.5 and r["lead_m"][0] < LEAD_MIN_X)
    return {
        "run": d.name, "replay": Path(args.get("replay") or "").name, "mask": args.get("mask"), "n": len(mv),
        # virtual camera ego-car mask: boxes / auto (share of moving
        # frames already switched to the YOLO-measured box) / fixed box
        "ego": ("rect" if args.get("ego_rect") else args.get("ego_mask") or "-")
        + (f" {round(100 * sum(1 for r in mv if r.get('ego_rect')) / n)}%" if args.get("ego_mask") == "auto" else ""),
        "ego_lead_%": round(100 * ego / n, 1), "e2e_ok_%": round(100 * acc_ok / n, 1), "stop_%": round(100 * stop / n, 1),
        "lane12": round(lane12, 3), "lead_x_p50": round(leadx[len(leadx) // 2], 1) if leadx else None,
        "still_n": len(st), "still_stop_%": round(100 * still_stop / max(1, len(st)), 1),
        "still_ego_%": round(100 * still_ego / max(1, len(st)), 1),
    }


def main() -> None:
    rows = [summarize(Path(x)) for x in sys.argv[1:]]
    keys = ["replay", "mask", "ego", "n", "ego_lead_%", "e2e_ok_%", "stop_%", "lane12", "lead_x_p50", "still_n", "still_stop_%", "still_ego_%"]
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r[k]) for k in keys))


if __name__ == "__main__":
    main()
