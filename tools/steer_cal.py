"""轉向校準（非線性搖桿，例如 GTA6）：低速定速前進，依序打 S 形轉向（先左 −u、再右 +u），
量每段的穩態偏航率 → 「搖桿量 → 曲率」曲線，給 lateral.steer_curve 與 G(v) 用。

  uv run python tools/steer_cal.py record                          # 預設 2.5 m/s、u = 0.3,0.6,1.0、每個 u 一個完整正弦（左 1.5 s、右 3 s、左 1.5 s）
  uv run python tools/steer_cal.py record --speed 3 --steps 0.3,0.6,1.0
  uv run python tools/steer_cal.py fit logs/steercal_….jsonl       # 印出曲線與建議設定

前提：rpbridge 在跑、車停在路上（前方 50 m 淨空、左側一個車道寬可借用）、追尾鏡頭在車後。
每個正弦最多往左偏約 1–2 m 再回來；接在 Mac 上的手把一動就中止、交還控制。
偏航率來自感知層（openpilot 位姿，失效時用光流；兩者都與鏡頭高度無關），車速來自光流。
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
        # 完整一個正弦（左 T → 右 2T → 左 T）：航向與側向位置都回到原點，連續做也不會越偏越遠；
        # 中間右轉 2T 的那段最接近穩態
        seq += [(f"L{u}a", args.step_s, -u), (f"R{u}", 2 * args.step_s, u), (f"L{u}b", args.step_s, -u),
                ("gap", args.gap_s, 0.0)]
    print(f"記錄到 {out}；動作：{len(seq)} 段，每段 {args.step_s}s；手把一動就中止")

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
                    print("人類接管 → 中止")
                    break
                f = src.read(timeout_s=0.03)
                if f is not None and (f.t_source_ns or f.t_capture_ns) == last_src:
                    f = None  # 重複內容（30 fps 遊戲以 60 fps 串流）：光流會量到 0 → 跳過
                if f is not None:
                    last_src = f.t_source_ns or f.t_capture_ns
                    plan = perc.process(f, None)
                    v, yaw = plan.v_est, plan.debug.get("yaw_rate")
                    if v is not None:
                        v_f = v if v_f is None else 0.7 * v_f + 0.3 * v  # 光流車速有雜訊 → 輕度平滑
                    fh.write(json.dumps({"t": f.t_capture_ns / 1e9, "t_send": now, "v": v, "v_f": v_f, "yaw": yaw,
                                         "steer": steer, "thr": thr, "brk": brk, "phase": phase}) + "\n")
                # 縱向：定速（低速；GTA 的油門是加速度，不是車速）
                vv = v_f if v_f is not None else 0.0
                if phase in ("launch", "settle") or phase.startswith(("L", "R")) or phase == "gap":
                    e = v_t - vv
                    thr = float(np.clip(0.16 + 0.08 * e, 0.0, 0.40))
                    brk = 0.0
                    if e < -1.5:
                        thr, brk = 0.0, 0.15
                # 階段切換
                if phase == "launch":
                    if abs(vv - v_t) < 1.0:
                        stable_since = stable_since or now
                        if now - stable_since > 1.0:
                            phase, seg_i, seg_t0 = "seg", 0, now
                    else:
                        stable_since = None
                    if now - t_start > 15:
                        print("15 秒內車速沒有穩定 → 中止")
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
            print("中止")
        finally:
            for _ in range(10):
                tx.send(Pad(), 0)
                time.sleep(0.01)
            rx.stop()
            src.stop()
    print(f"完成 → {out}\n下一步：uv run python tools/steer_cal.py fit {out.relative_to(ROOT)}")


def fit(rows: list[dict], tail_frac: float = 0.4) -> list[dict]:
    """每段取後段（tail_frac）的偏航率與車速中位數 → 曲率。"""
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
        sys.exit("沒有可用的轉向段")
    print("段       u      v(m/s)  偏航率(°/s)  曲率(1/m)")
    for s in segs:
        print(f"{s['name']:7s} {s['u']:+.2f}   {s['v']:5.2f}   {s['yaw_dps']:+7.2f}    {s['kappa']:+.4f}")
    # 左右平均（左 u<0 應得正曲率）
    us = sorted({abs(s["u"]) for s in segs})
    table = []
    for u in us:
        ks = [-s["kappa"] if s["u"] > 0 else s["kappa"] for s in segs if abs(abs(s["u"]) - u) < 1e-6]
        table.append((u, float(np.mean(ks)), ks))
    print("\n|u|    平均曲率   左/右")
    for u, k, ks in table:
        print(f"{u:.2f}   {k:+.4f}   {', '.join(f'{x:+.4f}' for x in ks)}")
    k_full = max(k for _, k, _ in table)
    curve = [[0.0, 0.0]] + [[round(u, 3), round(max(0.0, k) / k_full, 4)] for u, k, _ in table]
    print(f"\n滿舵曲率（取最大值）≈ {k_full:.4f} 1/m（半徑 {1 / max(k_full, 1e-6):.1f} m）")
    print("建議 configs/local.toml：\n[lateral]")
    print(f"steer_curve = {json.dumps(curve)}")
    print(f"# 低速滿舵曲率 {k_full:.4f}；gains（G(v) = 滿舵曲率）先用 GTA V 的高速遞減形狀")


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
