#!/usr/bin/env python3
"""Summary of one run.py log (logs/opbridge_xxx/run.jsonl): used each cycle of the long autonomous tests to find problems.

  uv run python tools/drive_summary.py logs/opbridge_20261120_194829 [--events]
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

import numpy as np


def summarize(d: Path, events: bool = False) -> dict:
    R = [json.loads(l) for l in open(d / "run.jsonl") if l.strip()]
    if not R:
        return {}
    t = np.array([r["t"] for r in R])
    dur = float(t[-1] - t[0])
    act = [r for r in R if r["active"]]
    mv = [r for r in act if r["v"] > 2]
    out = {"dir": d.name, "dur_s": round(dur), "engaged_pct": round(100 * len(act) / len(R))}
    if mv:
        out["speed_med_kph"] = round(3.6 * st.median(r["v"] for r in mv))
        out["speed_max_kph"] = round(3.6 * max(r["v"] for r in mv))
    g = collections.Counter((r.get("guard") or r.get("block") or "")[:40] for r in R if not r["active"])
    out["not_engaged"] = {k or "(waiting)": round(v * dur / len(R)) for k, v in g.most_common(6)}
    out["aeb"] = dict(collections.Counter(r["aeb"][0] for r in act if r.get("aeb") and r["aeb"][0]))
    rec = [r for r in R if r["rec"]]
    out["recovery_s"] = round(len(rec) * dur / len(R), 1)
    ll = [r["ll"] for r in mv if r.get("ll") and r["lane_src"] == "lane"]
    if ll:
        off = sorted(abs(0.5 * (a + b)) for a, b in ll)
        out["lane_off_med"] = round(off[len(off) // 2], 2)
        out["lane_off_p90"] = round(off[int(0.9 * len(off))], 2)
    # strong deceleration requests (planner aTarget ≤ −1.0) → actual speed change 1 s later
    if any("a_tgt" in r for r in R):
        v = np.array([r["v"] for r in R])
        dec = []
        for i, r in enumerate(R):
            if r["active"] and r.get("a_tgt", 0) <= -1.0 and r["v"] > 3:
                j = int(np.searchsorted(t, r["t"] + 1.0))
                if j < len(R):
                    dec.append((r["a_tgt"], (v[j] - v[i]) / max(1e-3, t[j] - t[i]), r["out"][1]))
        if dec:
            a = np.array(dec)
            out["strong_decel"] = {"n": len(dec), "req_med": round(float(np.median(a[:, 0])), 2),
                                   "got_med": round(float(np.median(a[:, 1])), 2),
                                   "thr_on_pct": round(float(100 * np.mean(a[:, 2] > 0.01)))}
    out["max_events"] = {k: sum(1 for r in R if k in (r.get("events") or [])) for k in ("excessiveActuation", "commIssue")}
    if events:
        prev = {}
        for r in R:
            for key, val in (("guard", (r.get("guard") or "")[:30]), ("rec", r["rec"]), ("active", r["active"])):
                if prev.get(key) != val:
                    print(f"  t={r['t']:7.1f} v={r['v']*3.6:5.1f} {key} -> {val!r}")
                    prev[key] = val
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("drive", type=Path)
    ap.add_argument("--events", action="store_true")
    a = ap.parse_args()
    s = summarize(a.drive, a.events)
    for k, v in s.items():
        print(f"{k:14s} {v}")


if __name__ == "__main__":
    main()
