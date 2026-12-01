"""Closed-loop cruise bench: openpilot's cruise rule -> opbridge's SpeedTracker -> a GTA car -> lagged camera speed.

Why: at a 60 km/h set speed the car surged around the set speed (2026-11-28, "the speed feels off"; free-cruise speed sd
4.7 km/h over cycles 70 and 86-88). This bench reproduces the loop in a second, so speed-control changes can be
compared before a live drive.

Pieces:
  car         a = alpha * throttle - beta * v with throttle on (cycle 70 van: 2.4, 0.079; a light car about twice
              that), about -0.7 m/s^2 coasting, -8 m/s^2 per unit of L2; the throttle reaches the wheels through a
              first-order lag (act_tau)
  road        slope as a slow random acceleration (sd 0.5 m/s^2) and the model braking briefly for the road ahead
              about every 20 s (E2E_LONG=3)
  speed       measured from the picture meas_delay late, noise 0.25 m/s, then opbridge's own median + rate filter
  openpilot   a = clip(smooth(v_set - v_ego, tau 1 s), -0.5, 2.0), jerk-limited (longitudinal_planner)

act_tau 1.0 s and meas_delay 1.0 s reproduce the real sd (5.0 vs 4.7 km/h for the van); they are the defaults.

  uv run python tools/cruise_sim.py                   # speed compensation variants on a heavy and a light car
  uv run python tools/cruise_sim.py --set kp=0.08     # a SpeedTrackConfig change on top of the current setup
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opbridge.actuators import SpeedPredictConfig, SpeedPredictor, SpeedTrackConfig, SpeedTracker  # noqa: E402
from opbridge.state import MotionEstimator  # noqa: E402

DT = 0.05
CARS = {"heavy": (2.4, 0.079), "light": (4.8, 0.12)}


def cruise_accel(v_set: float, v_ego: float, a_prev: float, a_tgt_prev: float) -> float:
    """openpilot longitudinal_planner.get_cruise_accel (smooth_value tau 1 s, A_CRUISE_MIN -0.5, ACCEL_MAX 2, jerk)."""
    target = a_prev + (DT / (1.0 + DT)) * ((v_set - v_ego) - a_prev)
    target = float(np.clip(target, -0.5, 2.0))
    j = float(np.interp(v_ego, [0.0, 10.0, 25.0, 40.0], [1.6, 1.2, 0.8, 0.6]))
    return float(np.clip(target, min(a_prev, a_tgt_prev) - j * DT, a_prev + j * DT))


def run(cfg: SpeedTrackConfig, predict: SpeedPredictConfig | None = None, lead_s: float = 0.0,
        seconds: float = 240.0, v0: float = 11.0, v_set: float = 16.67, alpha: float = 2.4, beta: float = 0.079,
        coast: float = 0.7, k_brake: float = 8.0, meas_delay: float = 1.0, noise: float = 0.25,
        act_tau: float = 1.0, seed: int = 0, throttle_max: float = 0.9, grade_sd: float = 0.5,
        grade_tau: float = 6.0, e2e_rate: float = 1 / 20.0) -> dict:
    rng = np.random.default_rng(seed)
    st = SpeedTracker(cfg, throttle_max=throttle_max)
    me = MotionEstimator(median_n=5, max_accel=5.0)
    sp = SpeedPredictor(predict, dt=DT) if predict is not None else None
    v, thr_eff = v0, 0.0
    hist: deque = deque([v0] * int(meas_delay / DT + 1), maxlen=int(meas_delay / DT + 1))
    a_cr = a_tgt = 0.0
    grade = 0.0  # slope as m/s^2 (bridges, ramps): an Ornstein-Uhlenbeck process
    e2e_until, e2e_a = -1.0, 0.0
    vs, thrs, brks = [], [], []
    for i in range(int(seconds / DT)):
        t = i * DT
        grade += -grade / grade_tau * DT + grade_sd * np.sqrt(2 * DT / grade_tau) * rng.normal()
        if t > e2e_until and rng.random() < e2e_rate * DT:
            e2e_until, e2e_a = t + rng.uniform(1.0, 3.0), -rng.uniform(0.3, 1.2)
        m = me.update(t, hist[0] + rng.normal(0.0, noise), 0.0)
        if sp is not None:
            v_ego = max(0.0, m.v + sp.corr)
        else:
            v_ego = m.v + (max(-3.0, min(3.0, m.a)) * lead_s if lead_s > 0 and m.v > 3 else 0.0)
        a_cr = cruise_accel(v_set, v_ego, a_cr, a_tgt)
        a_tgt = min(a_cr, e2e_a) if t < e2e_until else a_cr
        thr, brk = st.step(v_ego, a_tgt, v_ego, DT, a_meas=m.a, v_goal=v_set)
        if sp is not None:
            sp.step(thr, brk, m.v, DT)
        thr_eff += (DT / (act_tau + DT)) * (thr - thr_eff)
        a = alpha * thr_eff - beta * v if thr_eff > 0.02 else -coast
        a -= k_brake * brk + grade
        v = max(0.0, v + a * DT)
        hist.append(v)
        vs.append(v)
        thrs.append(thr)
        brks.append(brk)
    k = int(60 / DT)  # steady state: skip the first minute
    vs, thrs, brks = np.array(vs[k:]) * 3.6, np.array(thrs[k:]), np.array(brks[k:])
    return {"mean": vs.mean(), "sd": vs.std(), "p10": np.percentile(vs, 10), "p90": np.percentile(vs, 90),
            "coast": float(np.mean(thrs < 0.02)), "brake": float(np.mean(brks > 0.01))}


def score(cfg: SpeedTrackConfig, seeds: int, **kw) -> list[float]:
    """Speed sd (km/h) on [flat-heavy, flat-light, road-heavy, road-light]."""
    out = []
    for dist in ({"grade_sd": 0.0, "e2e_rate": 0.0}, {}):
        for alpha, beta in CARS.values():
            rs = [run(cfg, seed=s, alpha=alpha, beta=beta, **dist, **kw) for s in range(seeds)]
            out.append(float(np.mean([r["sd"] for r in rs])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", action="append", default=[], help="SpeedTrackConfig field=value (repeatable)")
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    base = SpeedTrackConfig()
    if a.set:
        base = replace(base, **{k: float(v) for k, v in (s.split("=", 1) for s in a.set)})
    variants = {
        "no compensation": {},
        "--speed-lead-s 1.0": {"lead_s": 1.0},
        "--speed-predict on": {"predict": SpeedPredictConfig()},
    }
    print(f"speed sd, km/h around a 60 set speed     {'flat':>13} {'road':>13}")
    print(f"{'':40} {'heavy':>6} {'light':>6} {'heavy':>6} {'light':>6}")
    for name, kw in variants.items():
        r = score(base, a.seeds, **kw)
        print(f"{name:40} {r[0]:6.1f} {r[1]:6.1f} {r[2]:6.1f} {r[3]:6.1f}")


if __name__ == "__main__":
    main()
