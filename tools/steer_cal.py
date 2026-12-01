"""Steering calibration (nonlinear stick, e.g. GTA6): drive forward at a low constant speed and steer in S-shapes (left −u first, then right +u),
measuring the steady-state yaw rate of each segment → a "stick amount → curvature" curve for lateral.steer_curve and G(v).

  uv run python tools/steer_cal.py record                          # default 2.5 m/s, u = 0.3,0.6,1.0, one full sine per u (left 1.5 s, right 3 s, left 1.5 s)
  uv run python tools/steer_cal.py record --speed 3 --steps 0.3,0.6,1.0
  uv run python tools/steer_cal.py fit logs/steercal_….jsonl       # print the curve and suggested settings

Assumes: rpbridge is running, the car is parked on a road (50 m clear ahead, one lane width free on the left to borrow), chase camera behind the car.
Each sine drifts at most about 1–2 m left and comes back; any input on a controller connected to the Mac aborts and hands back control.
Yaw rate comes from the perception layer (openpilot pose, optical flow when that fails; neither depends on camera height); speed comes from optical flow.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def cmd_record(args) -> None:
    from opgta6.app.config import load_config
    from opgta6.app.perception import PerceptionPipeline
    from opgta6.ipc.udp import CommandSender, TelemetryReceiver
    from opgta6.protocol import CMD_AUTOPILOT, Pad, stick_from_float, trigger_from_float
    from opgta6.sources.remoteplay import ShmSource

    cfg = load_config(args.config)
    cfg.perception.detector = False
    cfg.perception.lanes = False
    src = ShmSource(cfg.bridge.shm)
    src.start()
    perc = PerceptionPipeline(cfg)
    tx = CommandSender(cfg.bridge.host, cfg.bridge.cmd_port, claim="steer_cal")
    rx = TelemetryReceiver(cfg.bridge.host, cfg.bridge.telem_port, takeover=True).start()
    out = ROOT / "logs" / time.strftime("steercal_%Y%m%d_%H%M%S.jsonl")
    out.parent.mkdir(exist_ok=True)
    steps = [float(x) for x in args.steps.split(",")]
    seq: list[tuple[str, float, float]] = []
    for u in steps:
        # one full sine (left T → right 2T → left T): heading and lateral position both return to the start, so repeated runs do not drift further and further;
        # the 2T right turn in the middle is closest to steady state
        seq += [(f"L{u}a", args.step_s, -u), (f"R{u}", 2 * args.step_s, u), (f"L{u}b", args.step_s, -u),
                ("gap", args.gap_s, 0.0)]
    print(f"recording to {out}; actions: {len(seq)} segments, {args.step_s}s each; any controller input aborts")

    v_t = args.speed
    steer, thr, brk = 0.0, 0.0, 0.0
    phase, seg_i, seg_t0 = "launch", -1, None
    stable_since = None
    t_start = time.monotonic()
    v_f = None
    last_src = None
    with open(out, "w") as fh:
        try:
            while True:
                now = time.monotonic()
                tel, _ = rx.latest()
                if tel is not None and tel.override:
                    print("human takeover → abort")
                    break
                f = src.read(timeout_s=0.03)
                if f is not None and (f.t_source_ns or f.t_capture_ns) == last_src:
                    f = None  # duplicate content (a 30 fps game streamed at 60 fps): optical flow would measure 0 → skip
                if f is not None:
                    last_src = f.t_source_ns or f.t_capture_ns
                    plan = perc.process(f, None)
                    v, yaw = plan.v_est, plan.debug.get("yaw_rate")
                    if v is not None:
                        v_f = v if v_f is None else 0.7 * v_f + 0.3 * v  # optical-flow speed is noisy → light smoothing
                    fh.write(json.dumps({"t": f.t_capture_ns / 1e9, "t_send": now, "v": v, "v_f": v_f, "yaw": yaw,
                                         "steer": steer, "thr": thr, "brk": brk, "phase": phase}) + "\n")
                # longitudinal: constant speed (low speed; GTA's throttle sets acceleration, not speed)
                vv = v_f if v_f is not None else 0.0
                if phase in ("launch", "settle") or phase.startswith(("L", "R")) or phase == "gap":
                    e = v_t - vv
                    thr = float(np.clip(0.16 + 0.08 * e, 0.0, 0.40))
                    brk = 0.0
                    if e < -1.5:
                        thr, brk = 0.0, 0.15
                # phase switching
                if phase == "launch":
                    if abs(vv - v_t) < 1.0:
                        stable_since = stable_since or now
                        if now - stable_since > 1.0:
                            phase, seg_i, seg_t0 = "seg", 0, now
                    else:
                        stable_since = None
                    if now - t_start > 15:
                        print("speed did not settle within 15 seconds → abort")
                        break
                if phase == "seg" or (seg_i >= 0 and phase != "stop"):
                    name, dur, u = seq[seg_i]
                    phase, steer = name, u
                    if now - seg_t0 >= dur:
                        seg_i += 1
                        seg_t0 = now
                        if seg_i >= len(seq):
                            phase, steer = "stop", 0.0
                if phase == "stop":
                    thr, steer = 0.0, 0.0
                    brk = 0.35 if vv > 0.6 else 0.0
                    if vv <= 0.6:
                        break
                    if now - seg_t0 > 4.0:
                        break
                tx.send(Pad(lx=stick_from_float(steer), r2=trigger_from_float(thr), l2=trigger_from_float(brk)),
                        CMD_AUTOPILOT)
        except KeyboardInterrupt:
            print("aborted")
        finally:
            for _ in range(10):
                tx.send(Pad(), 0)
                time.sleep(0.01)
            rx.stop()
            src.stop()
    print(f"done → {out}\nnext: uv run python tools/steer_cal.py fit {out.relative_to(ROOT)}")


def fit(rows: list[dict], tail_frac: float = 0.4) -> list[dict]:
    """For each segment take the median yaw rate and speed of the tail (tail_frac) → curvature."""
    segs: list[dict] = []
    cur: list[dict] = []
    name = None
    for r in rows + [{"phase": "__end__"}]:
        if r["phase"] != name:
            if name and (name.startswith("L") or name.startswith("R")) and len(cur) >= 6:
                t = np.array([c["t"] for c in cur])
                tail = t >= t[0] + (1 - tail_frac) * (t[-1] - t[0])
                yaw = np.array([np.nan if c["yaw"] is None else c["yaw"] for c in cur], float)[tail]
                v = np.array([np.nan if c["v_f"] is None else c["v_f"] for c in cur], float)[tail]
                u = float(cur[0]["steer"])
                yaw_ss, v_ss = float(np.nanmedian(yaw)), float(np.nanmedian(v))
                if np.isfinite(yaw_ss) and np.isfinite(v_ss) and v_ss > 0.8:
                    segs.append({"name": name, "u": u, "v": v_ss, "yaw_dps": float(np.degrees(yaw_ss)),
                                 "kappa": yaw_ss / v_ss})
            cur, name = [], r["phase"]
        cur.append(r)
    return segs


def cmd_fit(args) -> None:
    rows = []
    for p in args.files:
        rows += [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]
    segs = fit(rows)
    if not segs:
        sys.exit("no usable steering segments")
    print("seg     u       v(m/s)  yaw(°/s)   curv(1/m)")
    for s in segs:
        print(f"{s['name']:7s} {s['u']:+.2f}   {s['v']:5.2f}   {s['yaw_dps']:+7.2f}    {s['kappa']:+.4f}")
    # average left and right (left u<0 should give positive curvature)
    us = sorted({abs(s["u"]) for s in segs})
    table = []
    for u in us:
        ks = [-s["kappa"] if s["u"] > 0 else s["kappa"] for s in segs if abs(abs(s["u"]) - u) < 1e-6]
        table.append((u, float(np.mean(ks)), ks))
    print("\n|u|    mean curv left/right")
    for u, k, ks in table:
        print(f"{u:.2f}   {k:+.4f}   {', '.join(f'{x:+.4f}' for x in ks)}")
    k_full = max(k for _, k, _ in table)
    curve = [[0.0, 0.0]] + [[round(u, 3), round(max(0.0, k) / k_full, 4)] for u, k, _ in table]
    print(f"\nfull-lock curvature (max) ≈ {k_full:.4f} 1/m (radius {1 / max(k_full, 1e-6):.1f} m)")
    print("suggested configs/local.toml:\n[lateral]")
    print(f"steer_curve = {json.dumps(curve)}")
    print(f"# low-speed full-lock curvature {k_full:.4f}; gains (G(v) = full-lock curvature) use the GTA V high-speed falloff shape for now")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--config", default="configs/local.toml")
    r.add_argument("--speed", type=float, default=2.5)
    r.add_argument("--steps", default="0.3,0.6,1.0")
    r.add_argument("--step-s", type=float, default=1.5)
    r.add_argument("--gap-s", type=float, default=1.0)
    f = sub.add_parser("fit")
    f.add_argument("files", nargs="+")
    args = ap.parse_args()
    {"record": cmd_record, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
