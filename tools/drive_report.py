"""Drive report: objective metrics from logs/drive_*/ (control.jsonl 60 Hz, plan.jsonl 20 Hz), for before/after comparisons when tuning.

  uv run python tools/drive_report.py logs/drive_20261119_110000_12345
  uv run python tools/drive_report.py $(ls -d logs/drive_* | tail -3)     # compare several

Metrics:
  engaged time/distance (v_est integral), disengagements (with reasons), recoveries, human overrides
  lateral: ego offset from openpilot's ego-lane center (when both line probabilities > 0.5) RMS / p95,
        steering reversals (per km, counted only when |steer| > 0.05), steering rate
  longitudinal: speed − target speed (while cruising), hard brakes (L2 > 0.5), speed-estimate jumps (fraction of neighbor differences > 3 m/s)
  perception: share of each lateral source, median openpilot ego-lane two-line probability
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for ln in p.read_text().splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass  # the last line may be incomplete if the program was killed
    return out


def report(d: Path) -> dict:
    ctl = load(d / "control.jsonl")
    plan = load(d / "plan.jsonl")
    r: dict = {"dir": d.name}
    if len(ctl) < 2:
        r["error"] = "no control log"
        return r
    t = np.array([c["t"] for c in ctl])
    dt = np.clip(np.diff(t, prepend=t[0]), 0, 0.2)
    st = np.array([c["state"] for c in ctl])
    eng = (st == "enabled") | (st == "overriding")
    v = np.array([c["v_est"] if c["v_est"] is not None else np.nan for c in ctl], float)
    steer = np.array([c["steer"] for c in ctl], float)
    brk = np.array([c["brake"] for c in ctl], float)
    vt = np.array([c["v_target"] for c in ctl], float)
    mode = [c.get("lat_mode", "") for c in ctl]
    r["total_s"] = float(t[-1] - t[0])
    r["engaged_s"] = float(dt[eng].sum())
    r["engaged_km"] = float(np.nansum(v[eng] * dt[eng]) / 1000.0)
    # disengagements (from engaged to disabled) and reasons
    reasons: Counter = Counter()
    n_dis = 0
    for i in range(1, len(ctl)):
        if st[i] == "disabled" and st[i - 1] in ("enabled", "overriding", "softDisabling"):
            n_dis += 1
            # the Chinese prefix below is the old "Disengaged" alert text; kept so older logs still parse
            why = next((a for a in ctl[i].get("alerts", []) if a.startswith(("Disengaged:", "已解除"))), "Disengaged: ?")
            reasons[why.replace("Disengaged: ", "").replace("已解除：", "")] += 1
    r["disengagements"] = n_dis
    r["disengage_reasons"] = dict(reasons)
    r["soft_disables"] = int(sum(1 for i in range(1, len(ctl)) if st[i] == "softDisabling" and st[i - 1] != "softDisabling"))
    r["recoveries"] = int(sum(1 for i in range(1, len(ctl)) if mode[i] == "recover:stop" and mode[i - 1] != "recover:stop"))
    r["override_s"] = float(dt[st == "overriding"].sum())
    # lateral: steering reversals (normal control only, recoveries excluded)
    normal = eng & np.array([not m.startswith("recover") for m in mode])
    s_n = steer[normal]
    sig = np.sign(np.where(np.abs(s_n) > 0.05, s_n, 0.0))
    sig = sig[sig != 0]
    rev = int(np.sum(sig[1:] != sig[:-1])) if len(sig) > 1 else 0
    r["steer_reversals_per_km"] = rev / max(r["engaged_km"], 1e-3)
    r["steer_abs_mean"] = float(np.mean(np.abs(s_n))) if len(s_n) else float("nan")
    ds = np.abs(np.diff(steer)) / np.maximum(dt[1:], 1e-3)
    r["steer_rate_p95"] = float(np.percentile(ds[normal[1:]], 95)) if normal[1:].any() else float("nan")
    # longitudinal
    cruise = normal & np.array([c.get("v_target", 0) > 0 for c in ctl]) & ~np.isnan(v)
    r["speed_err_mean"] = float(np.mean(np.abs(v[cruise] - vt[cruise]))) if cruise.any() else float("nan")
    hard = (brk > 0.5) & normal
    r["hard_brakes"] = int(np.sum(hard[1:] & ~hard[:-1]))
    vv = v[eng & ~np.isnan(v)]
    r["v_jump_frac"] = float(np.mean(np.abs(np.diff(vv)) > 3.0)) if len(vv) > 2 else float("nan")
    r["v_mean"] = float(np.nanmean(v[eng])) if eng.any() else float("nan")
    # perception (plan)
    if plan:
        srcs = Counter(p.get("src") or "none" for p in plan)
        n = sum(srcs.values())
        r["lat_sources"] = {k: round(v_ / n, 3) for k, v_ in srcs.most_common()}
        probs = [p["op_lanes"] for p in plan if p.get("op_lanes")]
        if probs:
            pm = np.array([min(x[1], x[2]) for x in probs])
            r["op_lane_min_median"] = float(np.median(pm))
            good = [p for p in plan if p.get("op_lanes") and min(p["op_lanes"][1], p["op_lanes"][2]) > 0.5
                    and p.get("op_center") is not None]
            if good:
                c = np.array([p["op_center"] for p in good])
                r["lane_center_rms"] = float(np.sqrt(np.mean(c ** 2)))
                r["lane_center_p95"] = float(np.percentile(np.abs(c), 95))
                r["lane_center_n"] = len(good)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = [report(d) for d in args.dirs]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    for r in rows:
        if "error" in r:
            print(f"{r['dir']}: {r['error']}")
            continue
        print(f"== {r['dir']}")
        print(f"  engaged {r['engaged_s']:.0f}/{r['total_s']:.0f} s, {r['engaged_km']:.2f} km, mean speed {r['v_mean']:.1f} m/s")
        print(f"  disengaged {r['disengagements']} ({r['disengage_reasons']}), soft disables {r['soft_disables']}, recoveries {r['recoveries']}, human override {r['override_s']:.1f} s")
        lc = (f"{r['lane_center_rms']:.2f} m RMS / p95 {r['lane_center_p95']:.2f} m (n={r['lane_center_n']})"
              if "lane_center_rms" in r else "— (openpilot saw no clear lane lines)")
        print(f"  lateral: lane-center offset {lc}; steering reversals {r['steer_reversals_per_km']:.0f}/km, mean |steer| {r['steer_abs_mean']:.3f}, "
              f"rate p95 {r['steer_rate_p95']:.2f}/s")
        print(f"  longitudinal: mean |v − v_tgt| {r['speed_err_mean']:.2f} m/s, {r['hard_brakes']} hard brakes, speed jumps {r['v_jump_frac']:.1%}")
        print(f"  perception: sources {r.get('lat_sources')}, median openpilot ego-lane two-line probability {r.get('op_lane_min_median', float('nan')):.2f}")


if __name__ == "__main__":
    main()
