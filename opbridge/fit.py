#!/usr/bin/env python3
"""Fit the game vehicle's throttle and steering response from opbridge closed-loop logs (logs/opbridge_*/run.jsonl, 20 Hz).

Throttle: a(t+L) = α·R2(t) − β·v(t) − γ (only segments with no brake, speed > 0.5 m/s, openpilot or unstuck pushing forward)
      → R2 = (a + β·v + γ)/α, i.e. PedalConfig throttle_hold = γ/α, throttle_per_speed = β/α, throttle_per_accel = 1/α
Steering: measured curvature κ = −yaw/v (right positive, same sign as the stick) at
t+L against stick u(t); effect = κ / G(v) (G = full-lock curvature at that speed)
      → median effect per |u| bin = new steer_curve points; best L = total delay from stick to camera yaw rate
Usage (project venv): uv run python opbridge/fit.py logs/opbridge_2026*   (open-loop replay logs are skipped automatically)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DT = 0.05


def load(d: Path) -> list[dict] | None:
    args = json.loads((d / "args.json").read_text()) if (d / "args.json").exists() else {}
    if not args.get("live") or not args.get("drive"):
        return None
    return [json.loads(line) for line in open(d / "run.jsonl")]


def central_accel(v: np.ndarray, half: int = 5) -> np.ndarray:
    """Central-difference acceleration over ±half samples (±0.25 s); NaN at both ends."""
    a = np.full_like(v, np.nan)
    a[half:-half] = (v[2 * half:] - v[:-2 * half]) / (2 * half * DT)
    return a


def fit_throttle(runs: list[list[dict]]) -> dict:
    best = None
    for lag in range(0, 13):  # 0–0.6 s
        X, Y = [], []
        for R in runs:
            v = np.array([r["v"] for r in R])
            acc = central_accel(v)
            for i in range(len(R) - lag):
                r = R[i]
                thr, brk = r["out"][1], r["out"][2]
                driving = r["active"] or r.get("rec") == "forward"
                if not driving or brk > 0 or v[i] < 0.5 or not math.isfinite(acc[i + lag]):
                    continue
                X.append([thr, -v[i], -1.0])
                Y.append(acc[i + lag])
        if len(Y) < 50:
            continue
        X, Y = np.array(X), np.array(Y)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X @ coef
        r2 = 1.0 - float(np.var(res)) / max(float(np.var(Y)), 1e-9)
        if best is None or r2 > best["r2"]:
            best = {"lag_s": lag * DT, "alpha": float(coef[0]), "beta": float(coef[1]), "gamma": float(coef[2]),
                    "r2": r2, "n": len(Y), "resid_std": float(np.std(res))}
    if best and best["alpha"] > 0:
        a, b, g = best["alpha"], best["beta"], best["gamma"]
        best["throttle_hold"] = g / a
        best["throttle_per_speed"] = b / a
        best["throttle_per_accel"] = 1.0 / a
        best["steady_r2_at"] = {f"{kph}km/h": round((b * kph / 3.6 + g) / a, 3) for kph in (10, 20, 30, 40, 50, 60)}
    return best or {}


def fit_steer(runs: list[list[dict]], gains) -> dict:
    best = None
    for lag in range(0, 41):  # 0–2.0 s
        us, ks, eff = [], [], []
        for R in runs:
            for i in range(len(R) - lag):
                r, r2 = R[i], R[i + lag]
                if not r["active"] or r.get("rec") or r2.get("rec"):
                    continue
                if r["v"] < 4.0 or r2["v"] < 4.0:
                    continue
                u = r["out"][0]
                k_meas = -r2["yaw"] / r2["v"]
                us.append(u)
                ks.append(k_meas)
                eff.append(k_meas / max(gains(r2["v"]), 1e-4))
        if len(us) < 40:
            continue
        us, ks, eff = np.array(us), np.array(ks), np.array(eff)
        if np.std(us) < 1e-4:
            continue
        corr = float(np.corrcoef(us, ks)[0, 1])
        if best is None or corr > best["corr"]:
            best = {"lag_s": lag * DT, "corr": corr, "n": len(us), "u": us, "eff": eff}
    if not best:
        return {}
    us, eff = best.pop("u"), best.pop("eff")
    bins = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7]
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (np.abs(us) >= lo) & (np.abs(us) < hi)
        if m.sum() >= 8:
            # make signs agree: effect / sign(u)
            e = eff[m] * np.sign(us[m])
            table.append({"u": round(float(np.median(np.abs(us[m]))), 3), "effect": round(float(np.median(e)), 4), "n": int(m.sum())})
    best["curve_bins"] = table
    # linear over the whole range: effect ≈ s·u
    s = float(np.sum(us * eff) / max(np.sum(us * us), 1e-9))
    best["linear_effect_per_u"] = s
    return best


def main() -> None:
    from opgta6.app.config import load_config

    dirs = [Path(x) for x in sys.argv[1:]] or sorted((ROOT / "logs").glob("opbridge_*"))
    runs, names = [], []
    for d in dirs:
        R = load(d)
        if R and sum(r["active"] for r in R) > 40:
            runs.append(R)
            names.append(d.name)
    print(f"closed-loop runs: {len(runs)} ({', '.join(n.replace('opbridge_', '') for n in names)})")
    cfg = load_config([ROOT / "configs/default.toml", ROOT / "configs/local.toml"])
    thr = fit_throttle(runs)
    print("\n[throttle] a(t+L) = alpha*R2 - beta*v - gamma")
    print(json.dumps(thr, indent=1))
    st = fit_steer(runs, cfg.lateral.gains)
    print("\n[steer] effect = kappa_meas / G(v) vs stick u")
    print(json.dumps(st, indent=1))
    per = []
    for n, R in zip(names, runs):
        t = fit_throttle([R])
        if t:
            per.append((n, round(t["alpha"], 2), round(t.get("throttle_per_speed", float("nan")), 4), round(t["r2"], 2), t["n"]))
    print("\n[throttle per run] name, alpha (m/s^2 per R2), R2-per-(m/s), r2, n")
    for p in per:
        print(" ", p)


if __name__ == "__main__":
    main()
