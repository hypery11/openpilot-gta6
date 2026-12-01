"""Analyze sim_eval logs: which stretches of track have large errors, which lateral source was in use, how accurate the speed estimate is.

  uv run python tools/sim_analyze.py logs/drive_YYYYmmdd_HHMMSS
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    d = Path(sys.argv[1])
    gt = [json.loads(x) for x in open(d / "gt.jsonl") if x.strip()]
    plans = [json.loads(x) for x in open(d / "plan.jsonl") if x.strip()]
    ctl = [json.loads(x) for x in open(d / "control.jsonl") if x.strip()]
    t_gt = np.array([r["t_ns"] for r in gt], float) / 1e9
    s_gt = np.array([r["s_m"] for r in gt])
    e_gt = np.array([r["lat_offset_m"] if r["lat_offset_m"] is not None else np.nan for r in gt])
    v_gt = np.array([r["v"] for r in gt])
    k_road = np.array([r["road_curvature"] for r in gt])
    off = np.array([bool(r.get("offroad")) for r in gt])
    # one segment per 50 m
    bins = np.arange(0, s_gt.max() + 50, 50)
    print(f"{'s_m':>6} {'R_m':>6} {'|e|max':>7} {'|e|mean':>7} {'v':>5} {'offroad':>7}  sources")
    t_plan = np.array([p["t_capture_ns"] / 1e9 for p in plans])
    for a, b in zip(bins[:-1], bins[1:]):
        m = (s_gt >= a) & (s_gt < b)
        if not m.any():
            continue
        emax = np.nanmax(np.abs(e_gt[m]))
        if emax < 0.8:
            continue
        k = np.nanmax(np.abs(k_road[m]))
        tm = t_gt[m]
        srcs = [p["src"] for p, t in zip(plans, t_plan) if tm.min() <= t <= tm.max()]
        from collections import Counter

        print(f"{a:6.0f} {1 / k if k > 1e-4 else float('inf'):6.0f} {emax:7.2f} {np.nanmean(np.abs(e_gt[m])):7.2f} "
              f"{v_gt[m].mean():5.1f} {off[m].sum() / 120:7.2f}  {dict(Counter(srcs))}")
    # speed estimate
    t_c = np.array([c["t"] for c in ctl])
    v_e = np.array([np.nan if c["v_est"] is None else c["v_est"] for c in ctl])
    v_g = np.interp(t_c, t_gt, v_gt)
    ok = np.isfinite(v_e) & (v_g > 3)
    err = v_e[ok] - v_g[ok]
    print(f"\nspeed estimate error (v>3): median {np.median(err):+.2f}, median |e| {np.median(np.abs(err)):.2f}, p90 {np.percentile(np.abs(err), 90):.2f} m/s")
    big = np.abs(err) > 3
    print(f"fraction with error > 3 m/s: {big.mean():.1%}")


if __name__ == "__main__":
    main()
