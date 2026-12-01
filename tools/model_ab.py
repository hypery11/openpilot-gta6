"""Compare two open-loop replays of the same recording (different driving models).

Each run is `opbridge/run.sh --replay logs/opbridge_X` with openpilot launched on a different model
(`OPGTA6_MODEL=<name> opbridge/launch_op.sh` loads driving_tinygrad.<name>.pkl). Replay noise: run the same model twice.

usage: uv run python tools/model_ab.py logs/opbridge_OLD logs/opbridge_NEW
"""
import json
import sys

import numpy as np


def load(d):
    return [json.loads(line) for line in open(f"{d}/run.jsonl")]


def summary(rows):
    mv = [r for r in rows if (r.get("v") or 0) > 3.0 and r.get("lane_probs")]
    lp = np.array([r["lane_probs"][1:3] for r in mv]) if mv else np.zeros((0, 2))
    both = float(np.mean((lp > 0.5).all(axis=1))) if len(lp) else float("nan")
    cen = [((r["ll"][0] + r["ll"][1]) / 2, r["frame"]) for r in mv if r.get("ll") and min(r["lane_probs"][1:3]) > 0.3]
    jit = float(np.std(np.diff([c for c, _ in cen]))) if len(cen) > 10 else float("nan")
    curv = np.array([r.get("md_curv") or 0.0 for r in mv])
    cj = float(np.std(np.diff(curv))) if len(curv) > 10 else float("nan")
    ego = sum(1 for r in mv if r.get("lead_m") and r["lead_m"][3] > 0.5 and r["lead_m"][0] < 14.25 and abs(r["lead_m"][1]) < 1.2)
    ms = [r.get("md_ms") for r in rows if r.get("md_ms")]
    drop = [r.get("md_drop") for r in rows if r.get("md_drop") is not None]
    return {
        "frames (v>3)": len(mv),
        "inner lane prob mean": round(float(lp.mean()), 3) if len(lp) else None,
        "both inner lanes > 0.5": round(both, 3),
        "lane-centre frames (lp>0.3)": len(cen),
        "lane-centre jitter (m/frame)": round(jit, 4),
        "md_curv jitter": round(cj, 5),
        "ego-as-lead rate": round(ego / max(1, len(mv)), 4),
        "model ms (median)": round(float(np.median(ms)), 1) if ms else None,
        "frame drop (mean)": round(float(np.mean(drop)), 3) if drop else None,
    }


a, b = sys.argv[1], sys.argv[2]
ra, rb = load(a), load(b)
# only the frames both replays have model output for (a new camera geometry recalibrates for a while at the start)
fa = {r["frame"] for r in ra if r.get("lane_probs")}
fb = {r["frame"] for r in rb if r.get("lane_probs")}
both = fa & fb
sa = summary([r for r in ra if r["frame"] in both])
sb = summary([r for r in rb if r["frame"] in both])
w = max(len(k) for k in sa)
print(f"{'':{w}}  {'OLD':>12}  {'NEW':>12}")
for k in sa:
    print(f"{k:{w}}  {str(sa[k]):>12}  {str(sb[k]):>12}")
