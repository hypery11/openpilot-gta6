import importlib.util
import math
from pathlib import Path

import numpy as np

from opgta6.control.vehicle import proxy_gain

spec = importlib.util.spec_from_file_location("sysid", Path(__file__).resolve().parents[1] / "tools" / "sysid.py")
sysid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sysid)


def synth_rows(v=12.0, dead=0.25, tau=0.22, gain=None, noise=0.002, seed=0, t0=0.0):
    """Synthesize one record: the yaw rate in each step segment = first-order lag response (with dead time)."""
    rng = np.random.default_rng(seed)
    g = proxy_gain(v) if gain is None else gain
    rows, t = [], t0
    yaw = 0.0
    dt = 0.05
    hist = []
    for u in sysid.STEPS:
        for steer in (u, 0.0, -u, 0.0):
            dur = 2.0 if steer else 1.5
            for _ in range(int(dur / dt)):
                hist.append((t, steer))
                past = [s for (tt, s) in hist if tt <= t - dead]
                u_eff = past[-1] if past else 0.0
                target = -u_eff * g * v  # stick right -> negative curvature -> negative yaw rate
                yaw += (target - yaw) * dt / tau
                rows.append({"t": t, "t_cap": t, "v": v + rng.normal(0, 0.05), "yaw": yaw + rng.normal(0, noise),
                             "steer": steer, "thr": 0.3, "brk": 0.0, "phase": "steps"})
                t += dt
    return rows


def test_fit_recovers_gain_and_timing():
    v = 12.0
    segs = sysid.fit_steps(synth_rows(v=v))
    assert len(segs) == 2 * len(sysid.STEPS)
    for s in segs:
        assert abs(s["G"] - proxy_gain(v)) / proxy_gain(v) < 0.05
        assert 0.2 <= s["dead_s"] <= 0.4
    taus = [s["tau_s"] for s in segs if "tau_s" in s]
    assert 0.1 < np.median(taus) < 0.35


def test_fit_writes_gain_table(tmp_path):
    files = []
    for i, v in enumerate((8.0, 17.0)):
        p = tmp_path / f"r{v}.jsonl"
        import json

        p.write_text("\n".join(json.dumps(r) for r in synth_rows(v=v, t0=1000.0 * i)))
        files.append(str(p))

    class A:
        pass

    a = A()
    a.files = files
    a.out = str(tmp_path / "gains.json")
    sysid.ROOT = Path("/")  # make out use an absolute path
    sysid.cmd_fit(a)
    from opgta6.control.vehicle import GainTable

    t = GainTable.load(a.out)
    assert len(t.v) == 2
    assert math.isclose(t(8.0), proxy_gain(8.0), rel_tol=0.08)
    assert math.isclose(t(17.0), proxy_gain(17.0), rel_tol=0.08)
