"""Measure how the game turns small left-stick inputs into steering, with the in-game deadzone left at its default.

Drives slowly and straight, then runs a list of steering patterns. Each pattern is an S (left T, right 2T,
left T) so the car ends up roughly where it started. The tool records the yaw rate (optical flow) and reports the
steady-state curvature of each pattern.

Patterns (comma-separated, each "kind:value"):
  x:0.2          plain left-stick X of 0.2
  y:0.2/-0.5     X 0.2 with the stick also pushed forward by 0.5 (does a radial deadzone let small X through?)
  y:0.2/0.5      same, pulled back
  p:0.08/0.35    pulse-density modulation: average X 0.08 made of 0 and ±0.35 pulses (sigma-delta at the send rate)

  uv run python tools/stick_probe.py record --speed 3 --patterns x:0.1,x:0.2,x:0.3,y:0.1/0.5,p:0.1/0.35
  uv run python tools/stick_probe.py fit logs/stickprobe_....jsonl

Needs rpbridge running, the player in a car on open ground (about 40 m clear ahead, a lane width either side),
the chase camera behind the car. Touching the Mac's controller aborts.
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


def parse_patterns(text: str) -> list[tuple[str, float, float]]:
    out = []
    for item in text.split(","):
        kind, _, val = item.strip().partition(":")
        a, _, b = val.partition("/")
        out.append((kind, float(a), float(b) if b else 0.0))
    return out


class Pulse:
    """First-order sigma-delta between 0 and ±amp: the average output equals the requested value."""

    def __init__(self) -> None:
        self.acc = 0.0

    def step(self, want: float, amp: float) -> float:
        self.acc += want
        if abs(self.acc) >= 0.5 * amp:
            q = amp if self.acc > 0 else -amp
        else:
            q = 0.0
        self.acc -= q
        return q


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
    tx = CommandSender(cfg.bridge.host, cfg.bridge.cmd_port, claim="stick_probe")
    rx = TelemetryReceiver(cfg.bridge.host, cfg.bridge.telem_port, takeover=True).start()
    out = ROOT / "logs" / time.strftime("stickprobe_%Y%m%d_%H%M%S.jsonl")
    out.parent.mkdir(exist_ok=True)
    seq: list[tuple[str, float, str, float, float]] = []  # (name, seconds, kind, signed x, y-or-amp)
    for kind, a, b in parse_patterns(args.patterns):
        tag = f"{kind}{a}/{b}"
        seq += [(f"L|{tag}", args.step_s, kind, -a, b), (f"R|{tag}", 2 * args.step_s, kind, a, b),
                (f"L|{tag}", args.step_s, kind, -a, b), ("gap", args.gap_s, "x", 0.0, 0.0)]
    print(f"recording to {out}: {len(seq)} segments; touching the controller aborts", flush=True)
    pulse = Pulse()
    v_t = args.speed
    phase, seg_i, seg_t0, stable_since, v_f, last_src = "launch", -1, None, None, None, None
    lx = ly = thr = brk = 0.0
    t_start = time.monotonic()
    with open(out, "w") as fh:
        try:
            while True:
                now = time.monotonic()
                tel, _ = rx.latest()
                if tel is not None and tel.override:
                    print("human input -> abort", flush=True)
                    break
                f = src.read(timeout_s=0.03)
                if f is not None and (f.t_source_ns or f.t_capture_ns) == last_src:
                    f = None
                if f is not None:
                    last_src = f.t_source_ns or f.t_capture_ns
                    plan = perc.process(f, None)
                    v, yaw = plan.v_est, plan.debug.get("yaw_rate")
                    if v is not None:
                        v_f = v if v_f is None else 0.7 * v_f + 0.3 * v
                    fh.write(json.dumps({"t": f.t_capture_ns / 1e9, "v": v, "v_f": v_f, "yaw": yaw, "lx": lx, "ly": ly,
                                         "phase": phase}) + "\n")
                vv = v_f or 0.0
                e = v_t - vv
                thr, brk = float(np.clip(0.16 + 0.08 * e, 0.0, 0.40)), 0.0
                if e < -1.5:
                    thr, brk = 0.0, 0.15
                if phase == "launch":
                    if abs(e) < 1.0:
                        stable_since = stable_since or now
                        if now - stable_since > 1.0:
                            phase, seg_i, seg_t0 = "seg", 0, now
                    else:
                        stable_since = None
                    if now - t_start > 15:
                        print("speed did not settle in 15 s -> abort", flush=True)
                        break
                if seg_i >= 0 and phase != "stop":
                    name, dur, kind, x, extra = seq[seg_i]
                    phase = name
                    if kind == "p":
                        lx, ly = pulse.step(x, extra), 0.0
                    elif kind == "y":
                        lx, ly = x, extra
                    else:
                        lx, ly = x, 0.0
                    if now - seg_t0 >= dur:
                        seg_i, seg_t0 = seg_i + 1, now
                        if seg_i >= len(seq):
                            phase = "stop"
                if phase == "stop":
                    lx = ly = thr = 0.0
                    brk = 0.35 if vv > 0.6 else 0.0
                    if vv <= 0.6 or now - seg_t0 > 4.0:
                        break
                tx.send(Pad(lx=stick_from_float(lx), ly=stick_from_float(ly), r2=trigger_from_float(thr),
                            l2=trigger_from_float(brk)), CMD_AUTOPILOT)
                time.sleep(max(0.0, 1.0 / args.rate - (time.monotonic() - now)))
        except KeyboardInterrupt:
            print("interrupted", flush=True)
        finally:
            for _ in range(10):
                tx.send(Pad(), 0)
                time.sleep(0.01)
            rx.stop()
            src.stop()
    print(f"done -> {out}", flush=True)


def cmd_fit(args) -> None:
    rows = [json.loads(line) for line in open(args.log)]
    segs: dict[str, list[float]] = {}
    cur, name = [], None
    for r in rows + [{"phase": "__end__"}]:
        if r["phase"] != name:
            if name and "|" in name and len(cur) >= 6:
                t = np.array([c["t"] for c in cur])
                tail = t >= t[0] + 0.6 * (t[-1] - t[0])  # last 40 %: steady state
                yaw = np.array([np.nan if c["yaw"] is None else c["yaw"] for c in cur], float)[tail]
                v = np.array([np.nan if c["v_f"] is None else c["v_f"] for c in cur], float)[tail]
                if np.isfinite(np.nanmedian(v)) and np.nanmedian(v) > 0.8:
                    k = -float(np.nanmedian(yaw)) / float(np.nanmedian(v))  # right-positive curvature
                    side = 1.0 if name.startswith("R") else -1.0
                    segs.setdefault(name.split("|", 1)[1], []).append(side * k)
            cur, name = [], r["phase"]
        cur.append(r)
    print(f"{'pattern':16} {'curvature (1/m, toward the stick)':>34}  segments")
    for tag, ks in segs.items():
        print(f"{tag:16} {np.mean(ks):+34.4f}  {len(ks)}  ({', '.join(f'{k:+.4f}' for k in ks)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--config", default=None)
    r.add_argument("--speed", type=float, default=3.0)
    r.add_argument("--patterns", default="x:0.1,x:0.2,x:0.3,y:0.1/-0.5,p:0.1/0.35")
    r.add_argument("--step-s", type=float, default=1.5)
    r.add_argument("--gap-s", type=float, default=1.0)
    r.add_argument("--rate", type=float, default=60.0, help="commands per second")
    f = sub.add_parser("fit")
    f.add_argument("log")
    a = ap.parse_args()
    cmd_record(a) if a.cmd == "record" else cmd_fit(a)


if __name__ == "__main__":
    main()
