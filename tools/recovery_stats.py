#!/usr/bin/env python3
"""Live effectiveness of stuck recovery (reads only logs/opbridge_*/run.jsonl; no PS5 needed).

One "recovery" = a run of non-empty rec in run.jsonl; one "stuck event" = recoveries following each other within 30 s. Outcome categories:
  freed            drove forward >= 10 m afterwards, not stuck again within 30 s
  re-stuck at once stuck again after less than 3 m forward (common: after reversing, normal control drives toward the same obstacle again)
  re-stuck later   drove a while, then got stuck again
  reverse blocked  reversed < 0.5 m (blocked behind too)
  no progress      not pushing afterwards (handed back, parked)
Reverse distance uses co_v (openpilot's camera odometry, positive when looking back): while reversing, v / v_ego are clipped to 0.

  uv run python tools/recovery_stats.py                    # all live logs (gta* profiles)
  uv run python tools/recovery_stats.py --since 20261122_1300
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DT = 0.05  # run.jsonl 20 Hz


def episodes(d: Path) -> list[dict]:
    rows = []
    with open(d / "run.jsonl") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    out, i, n = [], 0, len(rows)
    while i < n:
        if not rows[i].get("rec"):
            i += 1
            continue
        j, rev = i, []
        lv = rows[i].get("rec_lv")
        while j < n and rows[j].get("rec"):
            if rows[j]["rec"] in ("reverse", "coast"):
                rev.append(min(6.0, abs(float(rows[j].get("co_v") or 0.0))))
            j += 1
        med = [statistics.median(rev[max(0, q - 2):q + 3]) for q in range(len(rev))]
        t1 = rows[j - 1]["t"]
        fwd, k, again = 0.0, j, None
        while k < n and rows[k]["t"] - t1 < 30.0:
            if rows[k].get("rec"):
                again = rows[k]["t"] - t1
                break
            fwd += max(0.0, float(rows[k].get("v_ego") or 0.0)) * DT
            k += 1
        ended = k >= n and again is None and rows[-1]["t"] - t1 < 15.0
        thr = [float((r.get("out") or [0, 0, 0])[1]) for r in rows[j:k]]
        out.append({"log": d.name, "t": rows[i]["t"], "lv": lv, "rev_m": sum(med) * DT, "fwd_m": fwd, "again": again,
                    "ended": ended, "push": (statistics.mean(thr) if thr else 0.0)})
        i = j
    return out


def kind(e: dict) -> str:
    if e["again"] is None and e["fwd_m"] >= 10.0:
        return "freed"
    if e["rev_m"] < 0.5:
        return "reverse blocked"
    if e["again"] is not None:
        return "re-stuck at once" if e["fwd_m"] < 3.0 else "re-stuck later"
    return "no progress"


def main() -> None:
    ap = argparse.ArgumentParser(description="Stuck-recovery outcomes from live opbridge logs.")
    ap.add_argument("--since", default="", help="only logs named opbridge_<since> or later (e.g. 20261122_1300)")
    ap.add_argument("--profile", default="gta", help="args.json profile prefix (default: live GTA profiles)")
    a = ap.parse_args()
    eps = []
    for d in sorted((ROOT / "logs").glob("opbridge_*")):
        if a.since and d.name < f"opbridge_{a.since}":
            continue
        try:
            prof = json.loads((d / "args.json").read_text()).get("profile") or ""
        except (OSError, ValueError):
            continue
        if not prof.startswith(a.profile) or not (d / "run.jsonl").exists():
            continue
        eps += episodes(d)
    judged = [e for e in eps if not e["ended"]]
    if not judged:
        print("no recoveries in the selected logs")
        return
    print(f"{len(judged)} recoveries ({len(eps) - len(judged)} cut off by the end of a log)")
    for k, v in Counter(kind(e) for e in judged).most_common():
        print(f"  {v:4d}  {100 * v / len(judged):3.0f}%  {k}")
    # one stuck event = recoveries following each other within 30 s
    chains, cur = [], []
    for e in judged:
        if cur and e["log"] == cur[-1]["log"] and cur[-1]["again"] is not None:
            cur.append(e)
        else:
            if cur:
                chains.append(cur)
            cur = [e]
    if cur:
        chains.append(cur)
    freed = sum(1 for ch in chains if kind(ch[-1]) == "freed")
    print(f"{len(chains)} stuck incidents: {freed} freed ({100 * freed / len(chains):.0f}%), "
          f"attempts per incident {dict(sorted(Counter(min(len(ch), 5) for ch in chains).items()))} (5 = 5+)")
    by_lv = defaultdict(Counter)
    for e in judged:
        if e["lv"] is not None:
            by_lv[e["lv"]][kind(e)] += 1
    for lv in sorted(by_lv):
        c = by_lv[lv]
        tot = sum(c.values())
        print(f"  attempt level {lv}: {tot} recoveries, freed {c['freed']} ({100 * c['freed'] / tot:.0f}%), "
              f"re-stuck at once {c['re-stuck at once']}")


if __name__ == "__main__":
    main()
